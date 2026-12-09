#!/usr/bin/env python3
"""Entry point interaktif - tinggal Run di VSCode, tanpa argumen.

Jalan tanpa argumen -> menu. Tetap bisa dipakai dengan argumen (passthrough ke cli):
  python run.py replay 65
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cli  # noqa: E402


def _ask_films():
    print("\nMasukkan daftar nomine, satu judul per baris, format: Judul (Tahun)")
    print("Kosongkan baris lalu Enter kalau sudah selesai.\n")
    specs = []
    while True:
        line = input("  > ").strip()
        if not line:
            if len(specs) >= 2:
                break
            print("    (minimal 2 film untuk perbandingan kelompok)")
            continue
        specs.append(line)
    return specs


def menu():
    cli.cmd_health()
    while True:
        print("""
================= MENU logitoscar =================
  1) List semua ceremony (1-98)
  2) Replay ceremony lampau (peluang nomine dari data)
  3) Prediksi grup baru via TMDB live
  h) Health check lagi
  q) Keluar
===================================================""")
        pilih = input("Pilih: ").strip().lower()
        if pilih in ("q", "quit", "exit"):
            print("bye.")
            return 0
        if pilih in ("h", "health"):
            cli.cmd_health()
        elif pilih == "1":
            cli.cmd_list()
        elif pilih == "2":
            cer = input("  ceremony (1-98): ").strip()
            if not cer.isdigit():
                print("  masukkan angka ceremony")
                continue
            cli.cmd_replay(cer)
        elif pilih == "3":
            specs = _ask_films()
            cli.cmd_predict(specs)
        else:
            print("  pilihan tidak dikenal")


def main():
    args = sys.argv[1:]
    if args:
        return cli.main()  # pakai cli.py apa adanya
    return menu()


if __name__ == "__main__":
    sys.exit(main())
