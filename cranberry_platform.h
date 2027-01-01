#pragma once

#include <stdint.h>
#include <stdbool.h>

#ifdef UNICODE
#error "Platform code does not support UNICODE. Disable this option."
#endif

// To define implementation: CRANBERRY_PLATFORM_IMPL
#define CRANBERRY_PLATFORM_WIN32

#ifdef _MSC_BUILD
#define cran_restrict __restrict
#define cran_alignas(a) __declspec(align(a))
#define cran_typeof(a) __typeof__
#else
#define cran_restrict restrict
#define cran_typeof typeof
#endif

// General window API

// Platform specific struct for now
typedef struct
{
#ifdef CRANBERRY_PLATFORM_WIN32
	uint32_t Msg;
	uint64_t WParam;
	uint64_t LParam;
#endif // CRANBERRY_PLATFORM_WIN32
} cpl_window_callback_data;

typedef struct
{
#ifdef CRANBERRY_PLATFORM_WIN32
	void* Handle;
	void* HDC;
#endif // CRANBERRY_PLATFORM_WIN32
} cpl_window;

typedef uint64_t(*cpl_window_callback)(cpl_window* window, cpl_window_callback_data* data);

void cpl_write_bmp(char const* fileName, uint8_t* pixels, uint32_t width, uint32_t height);
cpl_window cpl_create_window(char const* windowName, uint32_t width, uint32_t height, cpl_window_callback calllback);
bool cpl_tick_window(cpl_window window);
void cpl_blit_bmp(cpl_window window, uint8_t* pixels, uint32_t width, uint32_t height);
void cpl_destroy_window(cpl_window window);

void cpl_open_file_with_default_app(char const* fileName);
void cpl_set_working_dir(char const* path);

// Timing

uint64_t cpl_timestamp_micro(void);

// Threads

uint32_t cpl_get_core_count();
void* cpl_create_thread(void(*function)(void*), void* data);
void cpl_destroy_thread(void* threadData);
void cpl_wait_on_thread(void* threadHandle);
#define cpl_infinite_wait (~(uint32_t)0)
// waitTime in milliseconds
// returns true when wait is complete
bool cpl_wait_on_threads(void** threadHandle, uint32_t count, uint32_t waitTime);

typedef void* cpl_thread_event;
cpl_thread_event cpl_create_thread_event();
void cpl_destroy_thread_event(cpl_thread_event threadEvent);
void cpl_signal_thread_event(cpl_thread_event threadEvent);
void cpl_wait_on_thread_event(cpl_thread_event threadEvent, uint32_t waitInMilliseconds);
void cpl_reset_thread_event(cpl_thread_event threadEvent);

#define cpl_volatile_load(value) ((volatile cran_typeof(*value)*)value)
#define cpl_volatile_store(value, set) (*((volatile cran_typeof(*value)*) = set)

uint32_t cpl_atomic_increment_u32(uint32_t volatile *atomic);
uint32_t cpl_atomic_decrement_u32(uint32_t volatile *atomic);
uint32_t cpl_atomic_compare_exchange_u32(uint32_t volatile *atomic, uint32_t compare, uint32_t exchange);
uint64_t cpl_atomic_compare_exchange_u64(uint64_t volatile *atomic, uint64_t compare, uint64_t exchange);
void *cpl_atomic_compare_exchange_ptr(void *volatile *atomic, void *compare, void *exchange);
void *cpl_atomic_exchange_ptr(void *volatile *atomic, void *exchange);
uint64_t cpl_atomic_or_u64(uint64_t volatile *atomic, uint64_t orValue);
uint64_t cpl_atomic_and_u64(uint64_t volatile *atomic, uint64_t andValue);

uint32_t cpl_first_bit_high_u32(uint32_t value);
uint32_t cpl_first_bit_low_u32(uint32_t value);
uint32_t cpl_bit_count_u32(uint32_t value);
uint32_t cpl_first_bit_high_u64(uint64_t value);
uint32_t cpl_first_bit_low_u64(uint64_t value);
uint32_t cpl_bit_count_u64(uint64_t value);

void cpl_fence_store_store();
void cpl_fence_load_load();
void cpl_fence_load_store();
void cpl_fence_store_load();
void cpl_fence_acquire();
void cpl_fence_release();

// Debug

void cpl_debug_break();

// File system

typedef enum
{
    cpl_open_file_read = 0x01,
    cpl_open_file_write = 0x02,
    cpl_open_file_create = 0x04,
    cpl_open_file_overwrite = 0x08
} cpl_open_file_option;

typedef void* cpl_file;

typedef struct
{
	void* Handle;
	void* Data;
} cpl_file_mapping;

cpl_file cpl_open_file(char const *filepath, uint32_t options); // Threadsafe
void cpl_close_file(cpl_file file);                             // Threadsafe
cpl_file_mapping cpl_map_file(cpl_file file);                  // Threadsafe
void cpl_unmap_file(cpl_file_mapping fileMapping);              // Threadsafe
void cpl_write_to_file(cpl_file file, void const *data, size_t size, uint32_t offset = 0);
void cpl_append_to_file(cpl_file file, void const *data, size_t size);
size_t cpl_file_size(cpl_file file);
bool cpl_does_file_exist(char const *filepath);

bool cpl_is_directory(char const *path);

typedef struct
{
    char const* Path;
    uintptr_t State;
} cpl_directory_iterator;

uint32_t constexpr cpl_max_file_path = 260;

typedef struct
{
    char String[cpl_max_file_path];
} cpl_path_string;

typedef struct
{
    cpl_path_string Path;
    bool IsDirectory;
} cpl_file_info;

bool cpl_iterate_directory(cpl_directory_iterator* iterator, cpl_file_info* fileInfo);

#ifdef CRANBERRY_PLATFORM_IMPL

#include <assert.h>
#include <stdlib.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wingdi.h>
#include <shellapi.h>
#include <intrin.h>

void cpl_open_file_with_default_app(char const* fileName)
{
	ShellExecuteA(0, 0, fileName, 0, 0, SW_SHOW);
}

void cpl_set_working_dir(char const* path)
{
	SetCurrentDirectoryA(path);
}

void cpl_write_bmp(char const* fileName, uint8_t* pixels, uint32_t width, uint32_t height)
{
	uint32_t const stride = 4;

	BITMAPFILEHEADER fileHeader = 
	{
		.bfType = 'MB', // BM inversed.
		.bfSize = sizeof(BITMAPFILEHEADER) + sizeof(BITMAPINFOHEADER) + width * height * stride,
		.bfOffBits = sizeof(BITMAPFILEHEADER) + sizeof(BITMAPINFOHEADER) // This is bytes, no bits. Lies!
	};

	BITMAPINFOHEADER bitmapInfoHeader =
	{
		.biSize = sizeof(BITMAPINFOHEADER),
		.biWidth = (LONG)width,
		.biHeight = (LONG)height,
		.biPlanes = 1,
		.biBitCount = (WORD)stride * 8,
		.biCompression = BI_RGB,
		.biSizeImage = 0 // 0 for BI_RGB is fine
	};

	// Write!
	{
		HANDLE fileHandle = CreateFileA(fileName, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);

		DWORD bytesWritten;
		WriteFile(fileHandle, &fileHeader, sizeof(BITMAPFILEHEADER), &bytesWritten, NULL);
		WriteFile(fileHandle, &bitmapInfoHeader, sizeof(BITMAPINFOHEADER), &bytesWritten, NULL);
		WriteFile(fileHandle, pixels, width * height * stride, &bytesWritten, NULL);

		CloseHandle(fileHandle);
	}
}

static LRESULT CALLBACK cpl_wnd_proc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
	cpl_window_callback callback = (cpl_window_callback)GetClassLongPtrA(hwnd, 0);
	if(callback == NULL)
	{
		return DefWindowProc(hwnd, msg, wParam, lParam);
	}
	cpl_window* window = (cpl_window*)GetWindowLongPtrA(hwnd, 0);
	cpl_window_callback_data data;
	data.Msg = msg;
	data.WParam = wParam;
	data.LParam = lParam;
	return callback(window, &data);
}

void cpl_create_window(cpl_window* window, char const* windowName, uint32_t width, uint32_t height, cpl_window_callback callback)
{
	HINSTANCE hinstance = GetModuleHandle(NULL);

	WNDCLASSA wndClass =
	{
		.lpfnWndProc = &cpl_wnd_proc,
		.cbClsExtra = sizeof(callback),
		.cbWndExtra = sizeof(window),
		.hInstance = hinstance,
		.lpszClassName = windowName
	};
	RegisterClassA(&wndClass);

	RECT rect =
	{
		.left = 0,
		.top = 0,
		.right = (LONG)width,
		.bottom = (LONG)height
	};

	AdjustWindowRect(&rect, WS_OVERLAPPEDWINDOW, FALSE);
	HWND hwnd = CreateWindowExA(
		0,
		windowName,
		windowName,
		WS_OVERLAPPEDWINDOW,
		CW_USEDEFAULT, CW_USEDEFAULT, rect.right - rect.left, rect.bottom - rect.top,
		NULL,
		NULL,
		hinstance,
		NULL
		);

	window->Handle = hwnd;
	window->HDC = GetDC(hwnd);

	SetClassLongPtrA(hwnd, 0, (LONG_PTR)callback);
	SetWindowLongPtrA(hwnd, 0, (LONG_PTR)window);
	ShowWindow(hwnd, SW_SHOWNORMAL);
}

bool cpl_tick_window(cpl_window* window)
{
	bool isAlive = true;

	MSG msg;
	while(PeekMessageW(&msg, window != NULL ? (HWND)window->Handle : NULL, 0, 0, PM_REMOVE))
	{
		if (msg.message == WM_QUIT)
		{
			isAlive = false;
		}
		else
		{
			TranslateMessage(&msg);
			DispatchMessage(&msg);
		}
	}

	return isAlive;
}

void cpl_blit_bmp(cpl_window* window, uint8_t* pixels, uint32_t width, uint32_t height)
{
	HDC windowDC = (HDC)window->HDC;

	RECT rect;
	GetClientRect((HWND)window->Handle, &rect);

	BITMAPINFO bitmapInfo;
	bitmapInfo.bmiHeader.biSize = sizeof(bitmapInfo.bmiHeader);
	bitmapInfo.bmiHeader.biWidth = width;
	bitmapInfo.bmiHeader.biHeight = height;
	bitmapInfo.bmiHeader.biPlanes = 1;
	bitmapInfo.bmiHeader.biBitCount = 32;
	bitmapInfo.bmiHeader.biCompression = BI_RGB;

	uint32_t windowWidth = rect.right - rect.left;
	uint32_t windowHeight = rect.bottom - rect.top;
	StretchDIBits(windowDC,
		0,
		windowHeight,
		windowWidth,
		-(int32_t)windowHeight,
		0,
		0,
		width,
		height,
		pixels,
		&bitmapInfo,
		DIB_RGB_COLORS,
		SRCCOPY
	);
}

void cpl_destroy_window(cpl_window* window)
{
	DestroyWindow((HWND)window->Handle);
}

uint64_t cpl_timestamp_micro( void )
{
	LARGE_INTEGER frequency;
	QueryPerformanceFrequency(&frequency);
	LARGE_INTEGER time;
	QueryPerformanceCounter(&time);
	uint64_t microSeconds = (uint64_t)time.QuadPart * 1000000;
	return microSeconds / (uint64_t)frequency.QuadPart;
}

uint32_t cpl_first_bit_high_u32(uint32_t value)
{
	unsigned long index;
	_BitScanReverse(&index, value);
	return index;
}

uint32_t cpl_first_bit_low_u32(uint32_t value)
{
	unsigned long index;
	_BitScanForward(&index, value);
	return index;
}

uint32_t cpl_bit_count_u32(uint32_t value)
{
	return (uint32_t)_mm_popcnt_u32(value);
}

uint32_t cpl_first_bit_high_u64(uint64_t value)
{
	unsigned long index;
	_BitScanReverse64(&index, value);
	return index;
}

uint32_t cpl_first_bit_low_u64(uint64_t value)
{
	unsigned long index;
	_BitScanForward64(&index, value);
	return index;
}

uint32_t cpl_bit_count_u64(uint64_t value)
{
	return (uint32_t)_mm_popcnt_u64(value);
}

// Thread API


typedef struct
{
	void(*function)(void*);
	void* data;
} thread_data_t;

static DWORD WINAPI platform_thread_callback(void* data)
{
	thread_data_t threadData = *(thread_data_t*)data;
	free(data);
	threadData.function(threadData.data);
	return 0;
}

uint32_t cpl_get_core_count()
{
	SYSTEM_INFO systemInfo;
	GetSystemInfo(&systemInfo);

	return systemInfo.dwNumberOfProcessors;
}

void* cpl_create_thread(void(*function)(void*), void* data)
{
	// TODO: custom allocator
	thread_data_t* threadData = (thread_data_t*)malloc(sizeof(thread_data_t));
	*threadData =
	{
		.function = function,
		.data = data
	};
	HANDLE threadHandle = CreateThread(NULL, 0, &platform_thread_callback, threadData, 0, NULL);
	assert(threadHandle != NULL);

	return threadHandle;
}

void cpl_destroy_thread(void* threadHandle)
{
	CloseHandle(threadHandle);
};

void cpl_wait_on_thread(void* threadHandle)
{
	WaitForSingleObjectEx(threadHandle, INFINITE, FALSE);
}

bool cpl_wait_on_threads(void** threadHandles, uint32_t count, uint32_t waitTime)
{
	DWORD result = WaitForMultipleObjectsEx(count, threadHandles, TRUE, waitTime, FALSE);
	return result == WAIT_OBJECT_0;
}

cpl_thread_event cpl_create_thread_event()
{
    return (cpl_thread_event)CreateEvent(NULL, FALSE, FALSE, NULL);
}

void cpl_destroy_thread_event(cpl_thread_event threadEvent)
{
    CloseHandle((HANDLE)threadEvent);
}

void cpl_signal_thread_event(cpl_thread_event threadEvent)
{
    BOOL result = SetEvent((HANDLE)threadEvent);
    assert(result);
}

void cpl_wait_on_thread_event(cpl_thread_event threadEvent, uint32_t waitInMilliseconds)
{
    DWORD result = WaitForSingleObject((HANDLE)threadEvent, waitInMilliseconds);
    assert(result != WAIT_FAILED);
}

void cpl_reset_thread_event(cpl_thread_event threadEvent)
{
    BOOL result = ResetEvent((HANDLE)threadEvent);
    assert(result);
}

uint32_t cpl_atomic_increment_u32(uint32_t volatile *atomic)
{
    return InterlockedIncrementNoFence(atomic);
}

uint32_t cpl_atomic_decrement_u32(uint32_t volatile *atomic)
{
    return InterlockedDecrementNoFence(atomic);
}

uint32_t cpl_atomic_compare_exchange_u32(uint32_t volatile *atomic, uint32_t compare, uint32_t exchange)
{
    return InterlockedCompareExchangeNoFence(atomic, exchange, compare);
}

uint64_t cpl_atomic_compare_exchange_u64(uint64_t volatile *atomic, uint64_t compare, uint64_t exchange)
{
    return InterlockedCompareExchangeNoFence64(reinterpret_cast<int64_t volatile *>(atomic), exchange, compare);
}

void *cpl_atomic_compare_exchange_ptr(void *volatile *atomic, void *compare, void *exchange)
{
    return InterlockedCompareExchangePointerNoFence(atomic, exchange, compare);
}

void *cpl_atomic_exchange_ptr(void *volatile *atomic, void *exchange)
{
    return InterlockedExchangePointerNoFence(atomic, exchange);
}

uint64_t cpl_atomic_or_u64(uint64_t volatile *atomic, uint64_t orValue)
{
    return InterlockedOr64NoFence(reinterpret_cast<int64_t volatile*>(atomic), orValue);
}

uint64_t cpl_atomic_and_u64(uint64_t volatile *atomic, uint64_t andValue)
{
    return InterlockedAnd64NoFence(reinterpret_cast<int64_t volatile*>(atomic), andValue);
}

void cpl_fence_store_store()
{
    // Assuminc x86-64 that already has store-store ordering
    // _mm_sfence();
}

void cpl_fence_load_load()
{
    // Assuming x86-64 that already has load-load ordering
    // _mm_lfence();
}

void cpl_fence_load_store()
{
    // Assuming x86-64 that already has load-store ordering
}

void cpl_fence_store_load()
{
    _mm_mfence();
}

void cpl_fence_acquire()
{
    cpl_fence_load_store();
    cpl_fence_load_load();
}

void cpl_fence_release()
{
    cpl_fence_load_store();
    cpl_fence_store_store();
}

void cpl_debug_break()
{
    if (IsDebuggerPresent())
    {
        DebugBreak();
    }
}

// File API

cpl_file cpl_open_file(char const *filepath, uint32_t options)
{
    DWORD access = 0;
    if ((options & cpl_open_file_read) != 0)
    {
        access |= GENERIC_READ;
    }

    if ((options & cpl_open_file_write) != 0)
    {
        access |= GENERIC_WRITE;
    }

    DWORD open = OPEN_EXISTING;
    if ((options & cpl_open_file_overwrite) != 0)
    {
        open = CREATE_ALWAYS;
    }
    else if ((options & cpl_open_file_create) != 0)
    {
        open = OPEN_ALWAYS;
    }

    HANDLE fileHandle = CreateFileA(filepath, access, FILE_SHARE_READ, NULL, open, FILE_ATTRIBUTE_NORMAL, NULL);
    if (fileHandle == INVALID_HANDLE_VALUE)
    {
        return NULL;
    }

    return (cpl_file)fileHandle;
}

void cpl_close_file(cpl_file file)
{
    CloseHandle((HANDLE)file);
}

cpl_file_mapping cpl_map_file(cpl_file file)
{
    HANDLE fileHandle = (HANDLE)file;
    HANDLE fileMapping = CreateFileMapping(fileHandle, NULL, PAGE_READONLY, 0, 0, NULL);
    void *map = MapViewOfFile(fileMapping, FILE_MAP_READ, 0, 0, 0);

	return { .Handle = fileMapping, .Data = map };
}

void cpl_unmap_file(cpl_file_mapping fileMapping)
{
    UnmapViewOfFile(fileMapping.Data);
    CloseHandle(fileMapping.Handle);
}

void cpl_write_to_file(cpl_file file, void const *data, size_t size, uint32_t offset)
{
    HANDLE fileHandle = (HANDLE)file;

    SetFilePointer(fileHandle, offset, NULL, FILE_BEGIN);

    DWORD bytesWritten;
    BOOL result = WriteFile(fileHandle, data, (DWORD)size, &bytesWritten, NULL);
    assert(result == TRUE);

    SetFilePointer(fileHandle, 0, NULL, FILE_BEGIN);
}

void cpl_append_to_file(cpl_file file, void const *data, size_t size)
{
    HANDLE fileHandle = (HANDLE)file;

    SetFilePointer(fileHandle, 0, NULL, FILE_END);
    DWORD bytesWritten;
    BOOL result = WriteFile(fileHandle, data, (DWORD)size, &bytesWritten, NULL);
    assert(result == TRUE);

    SetFilePointer(fileHandle, 0, NULL, FILE_BEGIN);
}

size_t cpl_file_size(cpl_file file)
{
    HANDLE fileHandle = (HANDLE)file;

    DWORD high;
    DWORD low;
    low = GetFileSize(fileHandle, &high);
    return ((size_t)high << 32ull) | low;
}

bool cpl_does_file_exist(char const *filepath)
{
    return GetFileAttributesA(filepath) != INVALID_FILE_ATTRIBUTES;
}

bool cpl_is_directory(char const *path)
{
    return (GetFileAttributesA(path) & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

bool cpl_iterate_directory(cpl_directory_iterator* iterator, cpl_file_info* fileInfo)
{
    bool isDone = false;

    WIN32_FIND_DATAA findData;
    if (iterator->State == 0)
    {
        HANDLE fileIterator = FindFirstFileA(iterator->Path, &findData);
        iterator->State = (uintptr_t)fileIterator;
        if (fileIterator == INVALID_HANDLE_VALUE)
        {
            isDone = true;
        }
    }
    else
    {
        if (FindNextFileA((HANDLE)iterator->State, &findData) == FALSE)
        {
            FindClose((HANDLE)iterator->State);
            isDone = true;
        }
    }

    // Ignore our recursive directories.
    while(strcmp(findData.cFileName, ".") == 0 || strcmp(findData.cFileName, "..") == 0)
    {
        if (FindNextFileA((HANDLE)iterator->State, &findData) == FALSE)
        {
            FindClose((HANDLE)iterator->State);
            isDone = true;
        }
    }

    static_assert(cpl_max_file_path >= MAX_PATH, "Maximum path values don't match.");
    memcpy(fileInfo->Path.String, findData.cFileName, MAX_PATH);
    fileInfo->IsDirectory = (findData.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
    return !isDone;
}

#endif // CRANBERRY_PLATFORM_IMPL
