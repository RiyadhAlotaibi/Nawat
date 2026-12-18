// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.
//
// Thin OS layer: memory-mapped files, UTF-8 command line and console I/O,
// timing and memory statistics. Everything else in Nawat is portable C++20.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nawat {

// A read-only memory mapping of a whole file. Paths are UTF-8 on all systems.
class MappedFile {
 public:
  MappedFile() = default;
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  bool open(const std::string& path, std::string& error);
  void close();
  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
#ifdef _WIN32
  void* file_ = nullptr;
  void* mapping_ = nullptr;
#endif
};

// Read a whole file into memory (UTF-8 path). Returns false on error.
bool read_file(const std::string& path, std::string& out);
bool write_file(const std::string& path, const void* data, size_t size);

// The process arguments as UTF-8 strings (uses the wide API on Windows so
// Arabic prompts survive the trip through the command line).
std::vector<std::string> utf8_args(int argc, char** argv);

// Prepare the console: UTF-8 output and ANSI escape processing on Windows.
void init_console();
bool stdout_is_terminal();
bool stdin_is_terminal();

// Read one line of UTF-8 text from stdin. Returns false on EOF.
bool read_line(std::string& line);

// Write UTF-8 text to stdout / stderr. On a Windows console this goes through
// the wide console API so Arabic renders correctly. Callers must pass whole
// code points (see Utf8Stream in tokenizer.h).
void write_stdout(const std::string& text);
void write_stderr(const std::string& text);

double now_seconds();
size_t peak_rss_bytes();
int physical_core_guess();

}  // namespace nawat
