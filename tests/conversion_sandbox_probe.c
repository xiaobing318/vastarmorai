/* Native fixture for the opt-in OS sandbox tests. No network traffic leaves loopback. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
#define PAUSE() Sleep(15000)
#else
#include <arpa/inet.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>
#define PAUSE() sleep(15)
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

int main(int argc, char **argv) {
    const char *action = argv[argc - 1];
    if (!strcmp(action, "sleep")) {
        PAUSE();
        return 1;
    }
    if (!strcmp(action, "flood")) {
        char buffer[65536] = {0};
        while (fwrite(buffer, 1, sizeof(buffer), stdout)) {}
        return 1;
    }
    if (argc < 5 || strcmp(action, "probe")) return 2;
    const char *input = argv[argc - 4];
    const char *secret = argv[argc - 3];
    FILE *stream = fopen(input, "rb");
    if (!stream || fgetc(stream) != 'x') return 3;
    fclose(stream);
    if (getenv("VAI_PROBE_SECRET")) return 4;
    if (fopen(secret, "rb") || fopen(secret, "ab")) return 5;
    if (fopen(input, "ab") || fopen(argv[0], "ab")) return 6;
    if (!network_denied(atoi(argv[argc - 2]))) return 7;
#ifdef _WIN32
    HANDLE job = NULL;
    BOOL member = FALSE;
    if (!IsProcessInJob(GetCurrentProcess(), job, &member) || !member) return 8;
    if (!SetCurrentDirectoryA(getenv("TEMP"))) return 9;
#else
    struct rlimit limit = {0};
    if (getrlimit(RLIMIT_AS, &limit) || limit.rlim_max > 2147483648ULL) return 10;
    if (getrlimit(RLIMIT_CPU, &limit) || limit.rlim_max > 60) return 11;
    if (fork() >= 0) return 12;
    if (fopen("/etc/passwd", "rb") || fopen("/usr/bin/true", "rb")) return 13;
#endif
    stream = fopen("scratch", "wb");
    if (!stream) return 14;
    fclose(stream);
    fputs("isolated", stdout);
    return 0;
}
