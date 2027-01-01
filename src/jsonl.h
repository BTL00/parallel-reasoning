// Intent: the JSONL file handling that both engines share: ids and resumable output files.
// Constraints: small helpers without llama.cpp types. Boundary conditions: see each function.
#pragma once

#include <nlohmann/json.hpp>

#include <fstream>
#include <string>

// Intent: the id of a record as text. Constraints: numbers become their JSON text. Boundary conditions: a missing id gives "".
inline std::string jsonl_id(const nlohmann::ordered_json & j) {
    const auto it = j.find("id");
    return it == j.end() ? "" : it->is_string() ? it->get<std::string>() : it->dump();
}

// Intent: open an output file so that new records start on their own line.
// Constraints: never changes existing records. Boundary conditions: a line that was cut off by a crash is ended first, so it spoils only itself.
inline std::ofstream jsonl_append(const std::string & path) {
    bool cut_off = false;
    {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (in && in.tellg() > 0) {
            in.seekg(-1, std::ios::end);
            cut_off = in.get() != '\n';
        }
    }
    std::ofstream out(path, std::ios::app | std::ios::binary);
    if (cut_off) {
        out << '\n';
    }
    return out;
}
