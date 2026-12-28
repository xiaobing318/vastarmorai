/* Single-use Windows x64 Impress export. The parent stages one private tree,
   creates a zero-capability AppContainer in a one-process Job, and checks the
   suspended token. This entry point accepts no paths, filters or commands. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>
#include <LibreOfficeKit/LibreOfficeKit.h>
/* LibreOfficeKitEnums.h, LibreOfficeKitDocumentType in SDK 26.2.7.3.
   That header's enum block also includes C++-only callback helpers. */
enum {
    LOK_DOCTYPE_PRESENTATION = 2,
    LOK_CALLBACK_STATUS_INDICATOR_START = 9, LOK_CALLBACK_STATUS_INDICATOR_SET_VALUE = 10,
    LOK_CALLBACK_STATUS_INDICATOR_FINISH = 11, LOK_CALLBACK_DOCUMENT_PASSWORD = 20,
    LOK_CALLBACK_DOCUMENT_PASSWORD_TO_MODIFY = 21, LOK_CALLBACK_ERROR = 22,
    LOK_CALLBACK_JSDIALOG = 46
};

/* Public LokHookFunction2 declaration in LibreOfficeKitInit.h. The SDK's
   Windows convenience loader uses ANSI paths. Use the Unicode loader with
   only our program directory and System32 in its search path instead. */
typedef LibreOfficeKit *(*InitKit)(const char *install_path, const char *user_profile_url);

static bool confined(void) {
    BOOL member = FALSE;
    HANDLE token;
    DWORD app = 0, bytes;
    TOKEN_GROUPS capabilities;
    if (!IsProcessInJob(GetCurrentProcess(), NULL, &member) || !member ||
        !OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
    bool ok = GetTokenInformation(token, TokenIsAppContainer, &app, sizeof(app), &bytes) && app &&
              GetTokenInformation(token, TokenCapabilities, &capabilities, sizeof(capabilities), &bytes) &&
              capabilities.GroupCount == 0;
    CloseHandle(token);
    return ok;
}

/* root is an absolute local drive path in UTF-8. The tails are fixed ASCII. */
static char *file_url(const char *root, size_t length, const char *tail) {
    static const char hex[] = "0123456789ABCDEF";
    char *url = malloc(8 + 3 * length + strlen(tail) + 1);
    if (!url) return NULL;
    memcpy(url, "file:///", 8);
    char *out = url + 8;
    for (size_t i = 0; i < length; ++i) {
        unsigned char c = (unsigned char)root[i];
        if (c == '\\') *out++ = '/';
        else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                 (i == 1 && c == ':') || strchr("-._~", c)) *out++ = (char)c;
        else {
            *out++ = '%';
            *out++ = hex[c >> 4];
            *out++ = hex[c & 15];
        }
    }
    strcpy(out, tail);
    return url;
}

/* The only diagnostic is a bounded sequence of fixed stage numbers. */
static HANDLE progress;
static void mark(unsigned char stage) {
    DWORD written;
    if (progress != INVALID_HANDLE_VALUE) WriteFile(progress, &stage, 1, &written, NULL);
}

/* The callback payload can contain document content. Record only the first
   occurrence of each supported event. Never affirm a prompt or supply a password. */
static void kit_event(int type, const char *payload, void *context) {
    static volatile LONG seen;
    const int events[] = {LOK_CALLBACK_STATUS_INDICATOR_START, LOK_CALLBACK_STATUS_INDICATOR_SET_VALUE,
                          LOK_CALLBACK_STATUS_INDICATOR_FINISH, LOK_CALLBACK_DOCUMENT_PASSWORD,
                          LOK_CALLBACK_DOCUMENT_PASSWORD_TO_MODIFY, LOK_CALLBACK_ERROR, LOK_CALLBACK_JSDIALOG};
    for (size_t i = 0; i < sizeof(events) / sizeof(events[0]); ++i) {
        if (type == events[i] && !(InterlockedOr(&seen, 1L << i) & (1L << i)))
            mark((unsigned char)(100 + type));
    }
    if (type == LOK_CALLBACK_DOCUMENT_PASSWORD || type == LOK_CALLBACK_DOCUMENT_PASSWORD_TO_MODIFY) {
        LibreOfficeKit *kit = context;
        kit->pClass->setDocumentPassword(kit, payload, NULL);
    }
}

static int convert(InitKit start, const char *program, const char *profile,
                   const char *input, const char *output) {
    mark(2);
    LibreOfficeKit *kit = start(program, profile);
    if (!kit || !kit->pClass || !LIBREOFFICEKIT_HAS(kit, setDocumentPassword) ||
        !kit->pClass->documentLoadWithOptions || !kit->pClass->destroy ||
        !kit->pClass->registerCallback || !kit->pClass->setDocumentPassword ||
        !kit->pClass->setOptionalFeatures) return 32;
    kit->pClass->registerCallback(kit, kit_event, kit);
    kit->pClass->setOptionalFeatures(kit, 0);
    mark(3);
    /* The kit's Batch option sets both LOKSilent dialog cancellation and
       the UNO Silent property before the document loader runs. */
    LibreOfficeKitDocument *doc = kit->pClass->documentLoadWithOptions(
        kit, input, "Batch=true,EnableMacrosExecution=false,MacroSecurityLevel=3");
    if (!doc || !doc->pClass || !LIBREOFFICEKIT_DOCUMENT_HAS(doc, getDocumentType) ||
        !doc->pClass->getDocumentType || !doc->pClass->saveAs || !doc->pClass->destroy) return 33;
    mark(4);
    if (doc->pClass->getDocumentType(doc) != LOK_DOCTYPE_PRESENTATION) return 34;
    mark(5);
    int saved = doc->pClass->saveAs(doc, output, "pdf",
        "{\"ExportHiddenSlides\":{\"type\":\"boolean\",\"value\":\"false\"},"
        "\"ExportNotesPages\":{\"type\":\"boolean\",\"value\":\"false\"}}");
    mark(6);
    doc->pClass->destroy(doc);
    mark(7);
    kit->pClass->destroy(kit);
    mark(8);
    return saved ? 0 : 35;
}

int wmain(int argc, wchar_t **argv) {
    (void)argv;
    if (argc != 1 || !confined()) return 26;
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX | SEM_NOGPFAULTERRORBOX);
    const DWORD search = LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
    if (!SetDefaultDllDirectories(search)) return 27;
    static wchar_t path[32768];
    static char program[4 * 32768];
    const wchar_t *suffix = L"\\tools\\libreoffice\\program\\vai-impress.exe";
    DWORD n = GetModuleFileNameW(NULL, path, 32768);
    if (n >= 32768 || n < wcslen(suffix) + 3 || path[1] != L':' || path[2] != L'\\' ||
        _wcsicmp(path + n - wcslen(suffix), suffix)) return 28;
    size_t root = n - wcslen(suffix);
    size_t directory = n - wcslen(L"\\vai-impress.exe");
    path[directory] = 0;
    if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, path, -1, program,
                             sizeof(program), NULL, NULL)) return 29;
    size_t bytes = strlen(program) - strlen("\\tools\\libreoffice\\program");
    char *profile = file_url(program, bytes, "/home/profile");
    char *input = file_url(program, bytes, "/input.pptx");
    char *output = file_url(program, bytes, "/out/input.pdf");
    if (!profile || !input || !output) return 29;
    wchar_t *tail = path + root;
    wcscpy(tail, L"\\home\\impress.stage");
    progress = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_NEW,
                            FILE_ATTRIBUTE_NORMAL, NULL);
    mark(1);
    wcscpy(tail, L"\\tools\\libreoffice\\program\\mergedlo.dll");
    HMODULE library = LoadLibraryExW(path, NULL, search);
    if (!library) return 30;
    union { FARPROC address; InitKit init; } hook;
    hook.address = GetProcAddress(library, "libreofficekit_hook_2");
    if (!hook.address) return 31;
    int result = convert(hook.init, program, profile, input, output);
    if (progress != INVALID_HANDLE_VALUE) CloseHandle(progress);
    free(output);
    free(input);
    free(profile);
    /* The SDK keeps the kit library loaded for the lifetime of the process. */
    return result;
}
