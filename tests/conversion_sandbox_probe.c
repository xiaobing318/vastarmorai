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

static int check_temp(const wchar_t *expected, const wchar_t *key, int stage) {
    wchar_t temp[32768];
    DWORD size = key ? GetEnvironmentVariableW(key, temp, 32768) : GetTempPathW(32768, temp);
    if (!size) return failure(stage, GetLastError());
    if (size >= 32768) return failure(stage, ERROR_INSUFFICIENT_BUFFER);
    while (size && temp[size - 1] == L'\\') temp[--size] = 0;
    if (!_wcsicmp(expected, temp)) return 0;
    /* Classify an unexpected location without printing it or opening it. */
    if (size >= 8 && !_wcsicmp(temp + size - 8, L"\\AC\\Temp")) return failure(6, ERROR_INVALID_DATA);
    if (size >= 10 && !_wcsicmp(temp + size - 10, L"\\TempState")) return failure(7, ERROR_INVALID_DATA);
    return failure(8, ERROR_INVALID_DATA);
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
    size = GetEnvironmentVariableW(L"VAI_PROBE_PROFILE_TEMP", expected, 32768);
    if (!size) return failure(2, GetLastError());
    if (size >= 32768) return failure(2, ERROR_INSUFFICIENT_BUFFER);
    result = check_temp(expected, L"TEMP", 3);
    if (!result) result = check_temp(expected, L"TMP", 4);
    if (!result) result = check_temp(expected, NULL, 5);
    if (result) return result;
    return writable(expected, 30);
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
    const ARG *action = argv[argc - 1];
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
