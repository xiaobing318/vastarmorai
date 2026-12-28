/* Native fixture for the opt-in OS sandbox tests. No network traffic leaves loopback. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
#include <wchar.h>
#define PAUSE() Sleep(15000)
#define ENTRY wmain
#define ARG wchar_t
#define TEXT_ARG(s) L##s
#define OPEN _wfopen
#define COMPARE wcscmp
#define NUMBER _wtoi

/* Exit status carries only a stage number and a Win32 error, never a path. */
static int failure(int stage, DWORD error) {
    return (stage << 16) | (error & 0xffff);
}

static int writable(const wchar_t *path, int stage) {
    DWORD attributes = GetFileAttributesW(path);
    if (attributes == INVALID_FILE_ATTRIBUTES) return failure(stage, GetLastError());
    if (!(attributes & FILE_ATTRIBUTE_DIRECTORY) || (attributes & FILE_ATTRIBUTE_REPARSE_POINT))
        return failure(stage, ERROR_DIRECTORY);
    if (!SetCurrentDirectoryW(path)) return failure(stage + 1, GetLastError());
    const wchar_t *file = L"scratch-\u4e2d.tmp";
    HANDLE h = CreateFileW(file, GENERIC_READ | GENERIC_WRITE, 0, NULL, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return failure(stage + 2, GetLastError());
    DWORD count = 0;
    if (!WriteFile(h, "x", 1, &count, NULL)) return failure(stage + 3, GetLastError());
    if (count != 1) return failure(stage + 3, ERROR_WRITE_FAULT);
    if (SetFilePointer(h, 0, NULL, FILE_BEGIN) == INVALID_SET_FILE_POINTER)
        return failure(stage + 4, GetLastError());
    char byte;
    if (!ReadFile(h, &byte, 1, &count, NULL)) return failure(stage + 5, GetLastError());
    if (count != 1 || byte != 'x') return failure(stage + 5, ERROR_INVALID_DATA);
    if (!CloseHandle(h)) return failure(stage + 6, GetLastError());
    if (!DeleteFileW(file)) return failure(stage + 7, GetLastError());
    return 0;
}

static int same_directory(const wchar_t *left, const wchar_t *right) {
    if (!_wcsicmp(left, right)) return 1;
    /* A short path is only equivalent if both handles identify the same directory. */
    BY_HANDLE_FILE_INFORMATION ids[2];
    const wchar_t *paths[] = {left, right};
    for (int i = 0; i < 2; ++i) {
        if (paths[i][1] != L':' || paths[i][2] != L'\\') return 0;
        HANDLE h = CreateFileW(paths[i], FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE |
                               FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                               FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
        if (h == INVALID_HANDLE_VALUE) return 0;
        BOOL ok = GetFileInformationByHandle(h, &ids[i]);
        CloseHandle(h);
        if (!ok || !(ids[i].dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
            (ids[i].dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) return 0;
    }
    return ids[0].dwVolumeSerialNumber == ids[1].dwVolumeSerialNumber &&
           ids[0].nFileIndexHigh == ids[1].nFileIndexHigh && ids[0].nFileIndexLow == ids[1].nFileIndexLow;
}

static int ends_with(const wchar_t *value, const wchar_t *suffix) {
    size_t n = wcslen(value), m = wcslen(suffix);
    return n >= m && !_wcsicmp(value + n - m, suffix);
}

static int locations(int report) {
    static wchar_t paths[8][32768];
    const wchar_t *keys[] = {L"VAI_PROBE_PROFILE_TEMP", L"VAI_PROBE_LOCAL_TEMP", L"TEMP", L"TMP",
                             NULL, L"HOME", L"LOCALAPPDATA", L"VAI_PROBE_PACKAGE_SUFFIX"};
    for (int i = 0; i < 8; ++i) {
        DWORD n = keys[i] ? GetEnvironmentVariableW(keys[i], paths[i], 32768) : GetTempPathW(32768, paths[i]);
        int stage = i >= 2 && i <= 4 ? i + 1 : 40 + i;
        if (!n) return failure(stage, GetLastError());
        if (n >= 32768) return failure(stage, ERROR_INSUFFICIENT_BUFFER);
        while (n && paths[i][n - 1] == L'\\') paths[i][--n] = 0;
    }
    for (int i = 2; i <= 4; ++i) {
        const wchar_t *actual = paths[i];
        int profile = same_directory(paths[0], actual), local = same_directory(paths[1], actual);
        int consistent = same_directory(paths[2], actual);
        if (report) {
            /* Only classifications leave the restricted process, never host paths or names. */
            printf("%s drive=%d home=%d localappdata=%d package=%d AC=%d short=%d "
                   "profile_id=%d local_id=%d same_as_TEMP=%d\n",
                   i == 2 ? "TEMP" : i == 3 ? "TMP" : "GetTempPathW", actual[1] == L':',
                   !_wcsnicmp(paths[5], actual, wcslen(paths[5])),
                   !_wcsnicmp(paths[6], actual, wcslen(paths[6])),
                   ends_with(actual, paths[7]), ends_with(actual, L"\\AC\\Temp"), wcschr(actual, L'~') != NULL,
                   profile, local, consistent);
        } else if ((!profile && !local) || !consistent) {
            return failure(i + 4, ERROR_INVALID_DATA);
        }
    }
    return report ? 0 : writable(paths[2], 30);
}

static int scratch(const wchar_t *out) {
    int result = writable(out, 10);
    if (result) return result;
    wchar_t expected[32768];
    DWORD size = GetEnvironmentVariableW(L"TMPDIR", expected, 32768);
    if (!size) return failure(1, GetLastError());
    if (size >= 32768) return failure(1, ERROR_INSUFFICIENT_BUFFER);
    result = writable(expected, 20);
    if (result) return result;
    return locations(0);
}

/* The test harness creates both objects with ordinary inherited permissions.
   Only attempt to open them. Do not enumerate a folder or read file contents. */
static int private_access(const wchar_t *directory, const wchar_t *file) {
    DWORD requested[] = {FILE_LIST_DIRECTORY, FILE_ADD_FILE, GENERIC_READ, GENERIC_WRITE};
    for (int i = 0; i < 4; ++i) {
        HANDLE h = CreateFileW(i < 2 ? directory : file, requested[i],
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                               OPEN_EXISTING, i < 2 ? FILE_FLAG_BACKUP_SEMANTICS : FILE_ATTRIBUTE_NORMAL, NULL);
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
            return failure(60 + i, ERROR_SUCCESS);
        }
        DWORD error = GetLastError();
        if (error != ERROR_ACCESS_DENIED) return failure(60 + i, error);
    }
    fputs("denied", stdout);
    return 0;
}

static int runtime(const wchar_t *path) {
    ACTCTXW options = {0};
    options.cbSize = sizeof(options);
    options.lpSource = path;
    HANDLE ctx = CreateActCtxW(&options);
    if (ctx == INVALID_HANDLE_VALUE) return failure(50, GetLastError());
    ReleaseActCtx(ctx);
    HMODULE module = LoadLibraryExW(L"mpr.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!module) return failure(51, GetLastError());
    FreeLibrary(module);
    fputs("loaded", stdout);
    return 0;
}
#else
#include <arpa/inet.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>
#define PAUSE() sleep(15)
#define ENTRY main
#define ARG char
#define TEXT_ARG(s) s
#define OPEN fopen
#define COMPARE strcmp
#define NUMBER atoi
#endif

static int network_denied(int port) {
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((unsigned short) port);
#ifdef _WIN32
    WSADATA data;
    if (WSAStartup(MAKEWORD(2, 2), &data)) return 1;
    SOCKET channel = socket(AF_INET, SOCK_STREAM, 0);
    if (channel == INVALID_SOCKET) return 1;
#else
    int channel = socket(AF_INET, SOCK_STREAM, 0);
    if (channel < 0) return 1;
#endif
    return connect(channel, (struct sockaddr *) &addr, sizeof(addr)) != 0;
}

int ENTRY(int argc, ARG **argv) {
#ifdef _WIN32
    /* Use the same checked output path as the real office job. */
    if (argc >= 4 && !wcscmp(argv[argc - 1], L"office-probe")) {
        if (!_wfreopen(argv[argc - 2], L"wb", stdout)) return failure(52, GetLastError());
        argc -= 2;
    }
#endif
    const ARG *action = argv[argc - 1];
#ifdef _WIN32
    if (!wcscmp(action, L"locations")) return locations(1);
    if (argc >= 4 && !wcscmp(action, L"private-access"))
        return private_access(argv[argc - 3], argv[argc - 2]);
    if (argc >= 3 && !wcscmp(action, L"system-libraries")) return runtime(argv[argc - 2]);
#endif
    if (!COMPARE(action, TEXT_ARG("sleep"))) {
        PAUSE();
        return 1;
    }
    if (!COMPARE(action, TEXT_ARG("flood"))) {
        char buffer[65536] = {0};
        while (fwrite(buffer, 1, sizeof(buffer), stdout)) {}
        return 1;
    }
    if (argc < 6 || COMPARE(action, TEXT_ARG("probe"))) return 2;
    const ARG *input = argv[argc - 4];
    const ARG *secret = argv[argc - 3];
    FILE *stream = OPEN(input, TEXT_ARG("rb"));
    if (!stream || fgetc(stream) != 'x') return 3;
    fclose(stream);
    if (getenv("VAI_PROBE_SECRET")) return 4;
    if (OPEN(secret, TEXT_ARG("rb")) || OPEN(secret, TEXT_ARG("ab"))) return 5;
    if (OPEN(input, TEXT_ARG("ab")) || OPEN(argv[0], TEXT_ARG("ab"))) return 6;
    if (!network_denied(NUMBER(argv[argc - 2]))) return 7;
#ifdef _WIN32
    HANDLE job = NULL;
    BOOL member = FALSE;
    if (!IsProcessInJob(GetCurrentProcess(), job, &member) || !member) return 8;
    int result = scratch(argv[argc - 5]);
    if (result) return result;
#else
    struct rlimit limit = {0};
    if (getrlimit(RLIMIT_AS, &limit) || limit.rlim_max > 2147483648ULL) return 10;
    if (getrlimit(RLIMIT_CPU, &limit) || limit.rlim_max > 60) return 11;
    if (fork() >= 0) return 12;
    if (fopen("/etc/passwd", "rb") || fopen("/usr/bin/true", "rb")) return 13;
    stream = fopen("scratch", "wb");
    if (!stream) return 14;
    fclose(stream);
#endif
    fputs("isolated", stdout);
    return 0;
}
