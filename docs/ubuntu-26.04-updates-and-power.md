# Ubuntu 26.04 更新与电源策略

适用于需要长期在线的 Ubuntu 26.04 Desktop / Server 主机，例如推理服务器、远程开发主机和构建服务器，默认禁止 APT 自动更新、更新触发的自动重启及系统睡眠，保留手动更新、重启和关机，不管理业务服务。

## 1. 首次使用与日常检查

这个可选的系统维护脚本独立于项目开发入口，环境初始化、构建和部署均不会自动调用。请先审阅 [脚本](../scripts/configure-ubuntu-26.04-updates-and-power.sh)，再在目标主机的脚本目录打开终端。**无参数运行会应用配置。** 首次查看状态请明确使用 `--check`。

| 使用场景                 | 命令                                         |
| ------------------------ | -------------------------------------------- |
| 查看当前系统状态（只读） | `sudo bash configure-ubuntu-26.04-updates-and-power.sh --check` |
| 首次应用或重新应用配置   | `sudo bash configure-ubuntu-26.04-updates-and-power.sh --apply` |
| 应用后验证或日常检查     | `sudo bash configure-ubuntu-26.04-updates-and-power.sh --check` |
| 查看帮助                 | `bash configure-ubuntu-26.04-updates-and-power.sh --help`       |

先核对维护窗口和更新策略，再决定是否执行 `--apply`。该操作会修改系统设置并校验结果，可重复执行，不需要重启系统。

## 2. 按需调整保护策略

按需编辑脚本顶部的配置参数。

```bash
nano configure-ubuntu-26.04-updates-and-power.sh
```

| 使用场景                       | 参数设置（其他参数保持所需值）                                                                                 |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| 禁止更新触发自动重启           | `AUTO_REBOOT="false"`                                                                                          |
| 完全手动维护（默认）           | `APT_UPDATE_LISTS_DAYS=0`、`APT_UNATTENDED_UPGRADE_DAYS=0`、`APT_TIMER_POLICY="disable"`                       |
| 自动安装安全更新，但不自动重启 | `AUTO_REBOOT="false"`、`APT_UPDATE_LISTS_DAYS=1`、`APT_UNATTENDED_UPGRADE_DAYS=1`、`APT_TIMER_POLICY="enable"` |
| 仅自动刷新索引，不自动安装     | `APT_UPDATE_LISTS_DAYS=1`、`APT_UNATTENDED_UPGRADE_DAYS=0`、`APT_TIMER_POLICY="enable"`                        |
| 禁止睡眠（默认）               | `SLEEP_POLICY="block"`                                                                                         |
| 恢复睡眠功能                   | `SLEEP_POLICY="unmask"`                                                                                        |
| 不修改现有睡眠策略             | `SLEEP_POLICY="keep"`                                                                                          |
| 尝试取消已有重启或关机计划     | `CANCEL_SCHEDULED_SHUTDOWN=1`（默认 `0` 仅检查）                                                               |

确认修改后，再应用并检查。

```bash
sudo bash configure-ubuntu-26.04-updates-and-power.sh --apply
sudo bash configure-ubuntu-26.04-updates-and-power.sh --check
```

启用定时器可能立即触发更新，自动安装仍可能重启受影响的服务，参数 `keep` 不会解除已有屏蔽，参数 `unmask` 也可能解除其他管理员设置的持久屏蔽。

## 3. 常用维护与排查命令

| 使用场景                           | 命令                                                              |
| ---------------------------------- | ----------------------------------------------------------------- |
| 查看计划重启或关机                 | `sudo shutdown --show`                                            |
| 确认计划不需要后取消               | `sudo shutdown -c`                                                |
| 查看正在运行的 APT 更新任务        | `systemctl is-active apt-daily.service apt-daily-upgrade.service` |
| 手动更新（维护窗口）               | `sudo apt update && sudo apt upgrade`                             |
| 手动重启（立即执行）               | `sudo reboot`                                                     |
| 手动关机（立即执行）               | `sudo poweroff`                                                   |
| 查看历史重启                       | `last -x`                                                         |
| 查看上一次启动日志（需已保留日志） | `sudo journalctl -b -1 -e`                                        |
| 查看 APT 配置备份                  | `sudo ls -lt /var/backups/ubuntu-system-protect/`                 |

## 4. 恢复原有配置

每次 `--apply` 都会创建独立的备份目录，包含 `before.txt`（原状态）、`files-before.txt`（文件原本是否存在）和被覆盖的 APT 文件副本。需要精确恢复时，先查看备份。

```bash
sudo ls -lt /var/backups/ubuntu-system-protect/
# 将 run.XXXXXXXX 替换为实际备份目录名。
BACKUP=/var/backups/ubuntu-system-protect/run.XXXXXXXX
sudo cat "$BACKUP/before.txt" "$BACKUP/files-before.txt"
```

按记录恢复被覆盖的文件（`sudo cp -a`），仅删除原本不存在且确认无需保留的脚本生成文件（`sudo rm`），并按原状态恢复定时器（`systemctl enable/disable --now`）和睡眠目标（`systemctl mask/unmask`），恢复后只执行 `--check`，不要再应用默认配置。

## 5. 注意事项

- 禁用自动更新后需定期手动安装安全更新，如果已有 APT 更新正在运行，应等待结束并再次检查重启计划，不要强制终止。
- 禁止 APT 自动重启并不等于禁止所有重启，断电、硬件故障、内核崩溃、其他管理员或独立更新机制（如 Snap）不在本脚本的控制范围内。
