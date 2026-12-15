#!/usr/bin/env bash
# ============================================================================
# Ubuntu 26.04 LTS 更新与电源策略脚本（UTF-8 / LF）
# 用法：sudo bash configure-ubuntu-26.04-updates-and-power.sh [--apply|--check|--help]。默认 --apply，--check 只读。
# 可重复执行。不安装软件、不主动重启或关机、不管理业务服务、不强制终止正在运行的 APT 更新。
# 限制：无法阻止断电、内核崩溃、硬件故障、其他管理员或第三方工具触发的重启。不控制 Snap 等独立更新机制。
# ============================================================================

# Bash 严格模式：未处理的错误、未定义变量或管道失败时退出。-E 使 ERR 陷阱继承至函数。
set -Eeuo pipefail
trap 'printf "[错误] 第 %s 行执行失败（退出码 %s）。可能已有部分配置生效，请检查上方输出。\n" "$LINENO" "$?" >&2' ERR

# ============================================================================
# 1. 用户可修改的配置区（只需调整本节）
# ============================================================================

# 1.1 作用：控制无人值守更新是否允许自动重启。候选值及影响：false = 禁止（推荐），true = 更新需要重启时允许，可能中断服务。不限制手动重启。
AUTO_REBOOT="false"

# 1.2 作用：控制有用户登录时是否允许自动重启（仅 AUTO_REBOOT=true 时有效）。
# 候选值及影响：false = 有用户登录时禁止，但无人登录时仍可能重启。true = 即使有用户登录也允许重启。后台服务运行不等于用户登录。
AUTO_REBOOT_WITH_USERS="false"

# 1.3 作用：设置 APT 自动刷新软件包索引的间隔（天）。候选值及影响：0 = 禁用，1 = 每天，2 = 每两天，其他正整数类推。不影响手动 apt update。
APT_UPDATE_LISTS_DAYS=0

# 1.4 作用：设置 APT 无人值守安装更新的间隔（天）。候选值及影响：0 = 禁用，1 = 每天，2 = 每两天，其他正整数类推。
# 注意：自动安装可能重启相关服务或改变 GPU 依赖。禁用后需在维护窗口手动 apt upgrade，定期安装安全更新。
APT_UNATTENDED_UPGRADE_DAYS=0

# 1.5 作用：控制 systemd 的 APT 周期更新定时器（apt-daily.timer / apt-daily-upgrade.timer）。
# 候选值及影响：disable = 停止并禁用定时器（不终止已运行的更新）。enable = 启用并启动定时器（可能立即补跑任务，不主动解除 mask）。keep = 保持现状。
# 恢复自动安全更新：通常将两个 APT 周期间隔设为 1，并将此项设为 enable。
APT_TIMER_POLICY="disable"

# 1.6 作用：控制系统睡眠、挂起、休眠到磁盘及混合睡眠，避免因睡眠导致服务离线。
# 候选值及影响：block = 持久屏蔽睡眠目标（含手动睡眠，不影响关机/重启）。unmask = 解除持久屏蔽（含其他管理员设置的屏蔽）。keep = 保持现状。
# unmask 仅恢复睡眠的可能性，不强制启用自动睡眠，其他电源策略或运行时屏蔽仍可能生效。锁屏、熄屏不受本项直接影响。
SLEEP_POLICY="block"

# 1.7 作用：控制是否取消已安排但尚未执行的关机/重启。候选值及影响：0 = 仅检查（推荐），1 = 尝试取消（也可能取消人工安排的任务）。
# 不会取消第三方调度器中尚未发起的任务，也无法逆转已经开始的关机。
CANCEL_SCHEDULED_SHUTDOWN=0

# ============================================================================
# 2. 内部实现（通常不需要修改）
# ============================================================================

# 沿用已有配置文件名避免重复覆盖。99 前缀通常晚于系统默认配置读取，最终生效值仍需验证。
APT_REBOOT_FILE=/etc/apt/apt.conf.d/99-no-auto-reboot
APT_PERIODIC_FILE=/etc/apt/apt.conf.d/99-disable-auto-updates
SLEEP_TARGETS=(sleep.target suspend.target hibernate.target hybrid-sleep.target suspend-then-hibernate.target)
APT_TIMERS=(apt-daily.timer apt-daily-upgrade.timer)
APT_SERVICES=(apt-daily.service apt-daily-upgrade.service)
WARNINGS=0
VERIFY_FAILURES=0
BACKUP_DIR=""

info() { printf '[信息] %s\n' "$*"; }
warn() { printf '[警告] %s\n' "$*" >&2; WARNINGS=$((WARNINGS + 1)); }
die() { printf '[错误] %s\n' "$*" >&2; exit 1; }
verify_fail() { printf '[校验失败] %s\n' "$*" >&2; VERIFY_FAILURES=$((VERIFY_FAILURES + 1)); }
section() { printf '\n========== %s ==========\n' "$*"; }

usage() {
    printf '%s\n' '用法：sudo bash configure-ubuntu-26.04-updates-and-power.sh [--apply|--check|--help]' \
        '  --apply：应用并检查配置（默认）。' \
        '  --check：只查看当前配置、APT 任务和重启计划，不修改系统。' \
        '  --help ：显示帮助。'
}

# 校验所有自定义参数，避免因拼写错误在已经修改系统之后才报错。
validate_config() {
    local key
    for key in AUTO_REBOOT AUTO_REBOOT_WITH_USERS; do
        [[ ${!key} == true || ${!key} == false ]] || die "$key 只能为 true 或 false。"
    done
    for key in APT_UPDATE_LISTS_DAYS APT_UNATTENDED_UPGRADE_DAYS; do
        [[ ${!key} =~ ^(0|[1-9][0-9]*)$ ]] || die "$key 必须为非负整数（无前导零）。"
    done
    [[ $CANCEL_SCHEDULED_SHUTDOWN == 0 || $CANCEL_SCHEDULED_SHUTDOWN == 1 ]] || \
        die "CANCEL_SCHEDULED_SHUTDOWN 只能为 0 或 1。"
    case "$APT_TIMER_POLICY" in disable|enable|keep) ;; *) die 'APT_TIMER_POLICY 无效。';; esac
    case "$SLEEP_POLICY" in block|unmask|keep) ;; *) die 'SLEEP_POLICY 无效。';; esac
}

preflight() {
    local cmd
    [[ $EUID -eq 0 ]] || die '请使用 sudo bash 执行。'
    for cmd in apt-config systemctl shutdown install mktemp cmp cp mv chmod grep cat rm; do
        command -v "$cmd" >/dev/null || die "缺少命令：$cmd"
    done
    [[ -r /etc/os-release ]] || die '无法识别操作系统。'
    # shellcheck disable=SC1091
    source /etc/os-release
    [[ ${ID:-} == ubuntu && ${VERSION_ID:-} == 26.04 ]] || \
        die "本脚本仅面向 Ubuntu 26.04；当前：${PRETTY_NAME:-未知}。"
    [[ -d /run/systemd/system ]] || die '当前环境不是运行中的 systemd 系统。'
    systemctl show --property=Version --value >/dev/null || die '无法连接 systemd 系统管理器。'
    info "操作系统：${PRETTY_NAME:-Ubuntu 26.04}"
}

# 这些查询命令在单元未启用/不活动时会返回非零，这是正常状态而不是脚本故障。
unit_enabled() { systemctl is-enabled "$1" 2>/dev/null || true; }
unit_active() { systemctl is-active "$1" 2>/dev/null || true; }
# 备份保存在 /var/backups（避免 APT 误读）。相同内容不重复写入，使用同目录临时文件原子替换，拒绝覆盖符号链接或非普通文件。
write_config() {
    local target=$1 dir tmp backup
    dir=${target%/*}
    [[ ! -L $target ]] || die "拒绝覆盖符号链接：$target"
    if [[ -e $target && ! -f $target ]]; then die "不是普通文件：$target"; fi
    if [[ ! -d $dir ]]; then install -d -m 0755 "$dir"; fi
    tmp=$(mktemp "$dir/.system-protect.XXXXXX")
    if ! cat > "$tmp" || ! chmod 0644 "$tmp"; then
        rm -f -- "$tmp"; die "无法生成 $target"
    fi
    if [[ -f $target ]] && cmp -s "$tmp" "$target"; then
        rm -f -- "$tmp"
        info "配置无变化：$target"
        return 0
    fi
    if [[ -f $target ]]; then
        backup="$BACKUP_DIR$target"
        if ! install -d -m 0700 "${backup%/*}" || ! cp -a -- "$target" "$backup"; then
            rm -f -- "$tmp"; die "无法备份 $target"
        fi
    fi
    if ! mv -fT -- "$tmp" "$target"; then
        rm -f -- "$tmp"; die "无法写入 $target"
    fi
    info "已写入：$target"
}

show_shutdown_plan() {
    # --show 仅查看现有计划，不会触发重启。-c 才会取消计划。
    if ! shutdown --show; then
        warn '无法确认当前的计划关机/重启状态，请手动执行 shutdown --show 检查。'
    fi
}

show_state() {
    local unit config
    section 'APT 当前有效配置（不是仅查看配置文件）'
    config=$(apt-config dump)
    printf '%s\n' "$config" | grep -E '^(Unattended-Upgrade::Automatic-Reboot(-WithUsers)?|APT::Periodic::(Enable|Update-Package-Lists|Unattended-Upgrade)) ' || true
    section '定时器和睡眠目标'
    for unit in "${APT_TIMERS[@]}" "${SLEEP_TARGETS[@]}"; do
        printf '%-32s 启用状态=%-16s 运行状态=%s\n' "$unit" "$(unit_enabled "$unit")" "$(unit_active "$unit")"
    done
    section 'APT 更新任务当前状态（只读）'
    for unit in "${APT_SERVICES[@]}"; do
        printf '%-32s 运行状态=%s\n' "$unit" "$(unit_active "$unit")"
    done
    section '计划关机/重启任务'
    show_shutdown_plan
    if [[ -e /run/reboot-required ]]; then
        info '系统提示需要重启（/run/reboot-required 存在）；请安排人工维护，不代表已安排自动重启。'
        if [[ -r /run/reboot-required.pkgs ]]; then cat /run/reboot-required.pkgs; fi
    fi
}

# 已运行的 apt/dpkg 可能使用旧配置。停止定时器不能撤销当前更新，不强制终止以免损坏 dpkg 数据库或留下不完整升级。
check_running_apt() {
    local unit state
    for unit in "${APT_SERVICES[@]}"; do
        state=$(unit_active "$unit")
        case "$state" in active|activating|deactivating|reloading)
            warn "$unit 当前为 $state；请等现有更新任务正常结束，并再次检查计划重启。";;
        esac
    done
}

apply_apt() {
    local unit state
    section '禁止或调整无人值守更新的重启与更新策略'
    write_config "$APT_REBOOT_FILE" <<EOF
// Managed by configure-ubuntu-26.04-updates-and-power.sh
// false: 禁止无人值守更新自动重启；true: 更新要求重启时允许。
Unattended-Upgrade::Automatic-Reboot "$AUTO_REBOOT";
// 仅当上一项为 true 时有效。false: 有用户登录时不自动重启。
Unattended-Upgrade::Automatic-Reboot-WithUsers "$AUTO_REBOOT_WITH_USERS";
EOF
    write_config "$APT_PERIODIC_FILE" <<EOF
// Managed by configure-ubuntu-26.04-updates-and-power.sh
// 0: 禁用周期任务；正整数: 执行间隔（天）。
APT::Periodic::Update-Package-Lists "$APT_UPDATE_LISTS_DAYS";
APT::Periodic::Unattended-Upgrade "$APT_UNATTENDED_UPGRADE_DAYS";
EOF
    case "$APT_TIMER_POLICY" in
        disable)
            for unit in "${APT_TIMERS[@]}"; do
                state=$(unit_enabled "$unit")
                case "$state" in
                    masked|masked-runtime) systemctl stop "$unit" ;;
                    not-found) warn "未找到定时器 $unit，跳过。" ;;
                    '') die "无法查询定时器 $unit 的状态。" ;;
                    *) systemctl disable --now "$unit" ;;
                esac
            done ;;
        enable)
            # --now 启动的是定时器。它可能立即触发更新。默认配置不会进入这里。
            for unit in "${APT_TIMERS[@]}"; do systemctl enable --now "$unit"; done ;;
        keep) info '保留 APT 定时器现状。' ;;
    esac
    if [[ $APT_TIMER_POLICY == disable && ( $APT_UPDATE_LISTS_DAYS != 0 || $APT_UNATTENDED_UPGRADE_DAYS != 0 ) ]]; then
        warn 'APT 周期参数非零，但定时器已禁用；正常的 systemd 周期任务不会触发。'
    fi
    if [[ $APT_TIMER_POLICY == enable && ( $APT_UPDATE_LISTS_DAYS != 0 || $APT_UNATTENDED_UPGRADE_DAYS != 0 ) ]]; then
        case "$(apt-config shell VALUE APT::Periodic::Enable)" in
            "VALUE='0'"|"VALUE='false'") warn 'APT::Periodic::Enable 已被其他配置关闭，周期任务可能不会执行。请检查 APT 配置。' ;;
        esac
    fi
    check_running_apt
}

apply_sleep() {
    section '配置睡眠目标'
    case "$SLEEP_POLICY" in
        # 不使用 --now，不主动停止已运行的目标，也不屏蔽重启/关机目标。
        block) systemctl mask "${SLEEP_TARGETS[@]}" ;;
        unmask) systemctl unmask "${SLEEP_TARGETS[@]}" ;;
        keep) info '保留系统睡眠目标现状。' ;;
    esac
}

# 验证真正生效的 APT 配置：如果有优先级更高的配置覆盖，明确报告错误。
verify_apt_value() {
    local key=$1 expected=$2 actual
    actual=$(apt-config shell VALUE "$key")
    if [[ $actual != "VALUE='$expected'" ]]; then
        verify_fail "$key 预期为 $expected，实际为 ${actual:-未定义}；请检查其他 APT 配置。"
    fi
}

verify_config() {
    local unit state
    section '验证预期配置'
    verify_apt_value Unattended-Upgrade::Automatic-Reboot "$AUTO_REBOOT"
    verify_apt_value Unattended-Upgrade::Automatic-Reboot-WithUsers "$AUTO_REBOOT_WITH_USERS"
    verify_apt_value APT::Periodic::Update-Package-Lists "$APT_UPDATE_LISTS_DAYS"
    verify_apt_value APT::Periodic::Unattended-Upgrade "$APT_UNATTENDED_UPGRADE_DAYS"
    for unit in "${APT_TIMERS[@]}"; do
        state=$(unit_enabled "$unit")
        case "$APT_TIMER_POLICY" in
            disable)
                case "$state" in disabled|masked|masked-runtime|not-found) ;; *) verify_fail "$unit 尚未禁用：$state";; esac
                state=$(unit_active "$unit")
                case "$state" in inactive|failed) ;; *) verify_fail "$unit 仍处于 $state";; esac ;;
            enable)
                [[ $state == enabled ]] || verify_fail "$unit 未持久启用：$state"
                [[ $(unit_active "$unit") == active ]] || verify_fail "$unit 未运行" ;;
        esac
    done
    for unit in "${SLEEP_TARGETS[@]}"; do
        state=$(unit_enabled "$unit")
        case "$SLEEP_POLICY" in
            block) [[ $state == masked ]] || verify_fail "$unit 未持久屏蔽：$state" ;;
            unmask) if [[ -z $state || $state == masked || $state == masked-runtime || $state == not-found ]]; then verify_fail "$unit 未确认解除屏蔽：${state:-未知}"; fi ;;
        esac
    done
    if (( VERIFY_FAILURES == 0 )); then info '已执行的配置项通过自动校验。'; fi
}

# ============================================================================
# 3. 主流程
# ============================================================================
main() {
    local mode=${1:---apply}
    [[ $# -le 1 ]] || { usage; exit 2; }
    case "$mode" in --help|-h) usage; return 0;; --apply|--check) ;; *) usage; exit 2;; esac
    validate_config
    preflight
    if [[ $mode == --check ]]; then
        show_state
        return 0
    fi
    # 每次应用创建独立备份目录，记录修改前状态及被覆盖文件。不是完整系统备份，不自动回滚。
    install -d -m 0700 /var/backups/ubuntu-system-protect
    BACKUP_DIR=$(mktemp -d /var/backups/ubuntu-system-protect/run.XXXXXXXX)
    show_state > "$BACKUP_DIR/before.txt" 2>&1
    # 区分原先不存在的文件与原先存在但无需覆盖的文件，便于人工恢复。
    local file
    for file in "$APT_REBOOT_FILE" "$APT_PERIODIC_FILE"; do
        if [[ -e $file || -L $file ]]; then
            printf 'present %s\n' "$file"
        else
            printf 'absent %s\n' "$file"
        fi
    done > "$BACKUP_DIR/files-before.txt"
    info "修改前的状态及被覆盖文件的备份目录：$BACKUP_DIR"

    section '检查已经安排的重启/关机'
    show_shutdown_plan
    if [[ $CANCEL_SCHEDULED_SHUTDOWN == 1 ]]; then
        if ! shutdown -c; then warn '取消计划任务命令未成功，请人工检查。'; fi
    fi
    apply_apt
    apply_sleep
    verify_config
    show_state
    section '执行结果'
    info "警告：$WARNINGS；校验失败：$VERIFY_FAILURES"
    info '脚本没有主动重启、关闭操作系统，也没有管理任何业务服务。'
    info '手动重启：sudo reboot；手动更新：sudo apt update && sudo apt upgrade'
    info '建议在维护窗口安装安全更新并在必要时人工重启。'
    if (( VERIFY_FAILURES > 0 )); then
        die '部分配置未达到预期，请根据以上校验结果排查后重新执行。'
    fi
}
main "$@"
