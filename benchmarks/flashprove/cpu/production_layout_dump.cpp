#include "production_layout.h"
#include <iostream>
using namespace flashcpu;
int main(int argc, char **argv) {
  try {
    if (argc != 9)
      throw std::runtime_error("usage: layout_dump L D H G DH F V LK");
    weight_layout::ShapeW s;
    s.moeMode = 0;
    s.L = std::stoi(argv[1]);
    s.d = std::stoull(argv[2]);
    const auto heads = std::stoull(argv[3]), kv = std::stoull(argv[4]);
    s.dh = std::stoull(argv[5]);
    s.dq = heads * s.dh;
    s.dkv = kv * s.dh;
    s.f = std::stoull(argv[6]);
    s.V = std::stoull(argv[7]);
    s.hdR = 1;
    while (s.hdR < heads + kv)
      s.hdR *= 2;
    if (!s.L || !s.d || !s.dh || !s.f || !s.V)
      throw std::runtime_error("empty shape");
    auto layout = weight_layout::layoutW(s, std::stoi(argv[8]), 2048, 0, 1);
    std::cout << "{\"rows\":" << layout.m0 << ",\"columns\":" << layout.k << ",\"units\":[";
    bool first = true;
    for (const auto &unit : layout.U) {
      if (!first)
        std::cout << ',';
      first = false;
      std::cout << "{\"kind\":" << unit.X << ",\"layer\":" << unit.l << ",\"digits\":" << unit.nlw
                << ",\"rows\":" << unit.rows << ",\"offset\":" << unit.off
                << ",\"column_bits\":" << unit.ncb << ",\"groups\":[";
      bool fg = true;
      for (const auto &g : unit.g) {
        if (!fg)
          std::cout << ',';
        fg = false;
        std::cout << "{\"extent\":" << g.R << ",\"class\":\"" << g.cls << "\",\"z\":" << g.z
                  << ",\"take\":" << g.take << ",\"column_bit\":" << g.cb0 << ",\"left\":" << g.left
                  << '}';
      }
      std::cout << "]}";
    }
    std::cout << "]}\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
