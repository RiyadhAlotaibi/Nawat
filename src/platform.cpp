// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.

#include "platform.h"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <psapi.h>
#include <shellapi.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nawat {

#ifdef _WIN32
static std::wstring widen(const std::string& s) {
  if (s.empty()) return {};
  int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
  std::wstring w(n, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
  return w;
}

static std::string narrow(const wchar_t* w, int len) {
  if (len <= 0) return {};
  int n = WideCharToMultiByte(CP_UTF8, 0, w, len, nullptr, 0, nullptr, nullptr);
  std::string s(n, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w, len, s.data(), n, nullptr, nullptr);
  return s;
}
#endif

// ------------------------------------------------------------------ mapping

MappedFile::~MappedFile() { close(); }

#ifdef _WIN32
bool MappedFile::open(const std::string& path, std::string& error) {
  close();
  HANDLE f = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
  if (f == INVALID_HANDLE_VALUE) {
    error = "cannot open " + path;
    return false;
  }
  LARGE_INTEGER sz;
  if (!GetFileSizeEx(f, &sz) || sz.QuadPart == 0) {
    CloseHandle(f);
    error = "cannot read size of " + path;
    return false;
  }
  HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!m) {
    CloseHandle(f);
    error = "cannot map " + path;
    return false;
  }
  void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
  if (!p) {
    CloseHandle(m);
    CloseHandle(f);
    error = "cannot map view of " + path;
    return false;
  }
  file_ = f;
  mapping_ = m;
  data_ = static_cast<const uint8_t*>(p);
  size_ = (size_t)sz.QuadPart;
  return true;
}

void MappedFile::close() {
  if (data_) UnmapViewOfFile(data_);
  if (mapping_) CloseHandle(mapping_);
  if (file_) CloseHandle(file_);
  data_ = nullptr;
  mapping_ = nullptr;
  file_ = nullptr;
  size_ = 0;
}
#else
bool MappedFile::open(const std::string& path, std::string& error) {
  close();
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    error = "cannot open " + path;
    return false;
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size == 0) {
    ::close(fd);
    error = "cannot read size of " + path;
    return false;
  }
  void* p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) {
    error = "cannot map " + path;
    return false;
  }
  data_ = static_cast<const uint8_t*>(p);
  size_ = (size_t)st.st_size;
  return true;
}

void MappedFile::close() {
  if (data_) munmap(const_cast<uint8_t*>(data_), size_);
  data_ = nullptr;
  size_ = 0;
}
#endif

// ------------------------------------------------------------------ files

static FILE* open_utf8(const std::string& path, const char* mode) {
#ifdef _WIN32
  return _wfopen(widen(path).c_str(), widen(mode).c_str());
#else
  return std::fopen(path.c_str(), mode);
#endif
}

bool read_file(const std::string& path, std::string& out) {
  FILE* f = open_utf8(path, "rb");
  if (!f) return false;
  out.clear();
  char buf[1 << 16];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
  std::fclose(f);
  return true;
}

bool write_file(const std::string& path, const void* data, size_t size) {
  FILE* f = open_utf8(path, "wb");
  if (!f) return false;
  bool ok = std::fwrite(data, 1, size, f) == size;
  return std::fclose(f) == 0 && ok;
}

// ------------------------------------------------------------------ console

std::vector<std::string> utf8_args(int argc, char** argv) {
  std::vector<std::string> args;
#ifdef _WIN32
  (void)argv;
  int n = 0;
  LPWSTR* w = CommandLineToArgvW(GetCommandLineW(), &n);
  if (w) {
    for (int i = 0; i < n; ++i) args.push_back(narrow(w[i], (int)wcslen(w[i])));
    LocalFree(w);
    return args;
  }
#endif
  for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
  return args;
}

void init_console() {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  for (DWORD id : {STD_OUTPUT_HANDLE, STD_ERROR_HANDLE}) {
    HANDLE h = GetStdHandle(id);
    DWORD mode = 0;
    if (h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode))
      SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
  }
#endif
}

bool stdout_is_terminal() {
#ifdef _WIN32
  return _isatty(_fileno(stdout)) != 0;
#else
  return isatty(STDOUT_FILENO) != 0;
#endif
}

bool stdin_is_terminal() {
#ifdef _WIN32
  return _isatty(_fileno(stdin)) != 0;
#else
  return isatty(STDIN_FILENO) != 0;
#endif
}

#ifdef _WIN32
static bool write_console(DWORD which, FILE* fallback, const std::string& text) {
  HANDLE h = GetStdHandle(which);
  DWORD mode = 0;
  if (h == INVALID_HANDLE_VALUE || !GetConsoleMode(h, &mode)) {
    std::fwrite(text.data(), 1, text.size(), fallback);
    std::fflush(fallback);
    return true;
  }
  std::wstring w = widen(text);
  DWORD written = 0;
  return WriteConsoleW(h, w.data(), (DWORD)w.size(), &written, nullptr) != 0;
}
#endif

void write_stdout(const std::string& text) {
#ifdef _WIN32
  write_console(STD_OUTPUT_HANDLE, stdout, text);
#else
  std::fwrite(text.data(), 1, text.size(), stdout);
  std::fflush(stdout);
#endif
}

void write_stderr(const std::string& text) {
#ifdef _WIN32
  write_console(STD_ERROR_HANDLE, stderr, text);
#else
  std::fwrite(text.data(), 1, text.size(), stderr);
  std::fflush(stderr);
#endif
}

bool read_line(std::string& line) {
  line.clear();
#ifdef _WIN32
  HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
  DWORD mode = 0;
  if (h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode)) {
    std::wstring acc;
    wchar_t buf[1024];
    for (;;) {
      DWORD n = 0;
      if (!ReadConsoleW(h, buf, 1024, &n, nullptr) || n == 0) {
        if (acc.empty()) return false;
        break;
      }
      acc.append(buf, n);
      if (!acc.empty() && acc[0] == 0x1A) return false;  // Ctrl+Z
      if (acc.find(L'\n') != std::wstring::npos) break;
    }
    while (!acc.empty() && (acc.back() == L'\n' || acc.back() == L'\r')) acc.pop_back();
    line = narrow(acc.data(), (int)acc.size());
    return true;
  }
#endif
  if (!std::getline(std::cin, line)) return false;
  if (!line.empty() && line.back() == '\r') line.pop_back();
  return true;
}

// ------------------------------------------------------------------ stats

double now_seconds() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

size_t peak_rss_bytes() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS pmc;
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return pmc.PeakWorkingSetSize;
  return 0;
#else
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) != 0) return 0;
#ifdef __APPLE__
  return (size_t)ru.ru_maxrss;
#else
  return (size_t)ru.ru_maxrss * 1024;
#endif
#endif
}

int physical_core_guess() {
#ifdef _WIN32
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
  if (len > 0) {
    std::vector<uint8_t> buf(len);
    auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) {
      int cores = 0;
      for (DWORD off = 0; off < len;) {
        auto* p = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (p->Relationship == RelationProcessorCore) ++cores;
        off += p->Size;
      }
      if (cores > 0) return cores;
    }
  }
#endif
  int hw = (int)std::thread::hardware_concurrency();
  if (hw <= 0) return 4;
  return hw >= 4 ? hw / 2 : hw;
}

}  // namespace nawat
