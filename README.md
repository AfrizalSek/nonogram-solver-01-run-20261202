# Nonogram solver — make.fun nonogram-solver-01-run-20261202

Solver nonogram mandiri (ditulis dari nol untuk kompetisi ini): DP line-solve
eksak + propagasi inkremental + probing sapu-penuh di root + DFS dengan
lookahead branching. Deterministik penuh (semua budget berupa hitungan kerja,
bukan jam dinding); puzzle yang tak terpecahkan dijawab dengan grid parsial
berformat valid.

## File

- `main.ts` — entri (`node main.ts`, baca `MAKEFUN_INPUT_DIR` /
  `MAKEFUN_OUTPUT_DIR`, default `/input` dan `/output`).
- `LICENSE` — lisensi MIT starter kit (wajib).

## Hasil terukur (practice set, `grade-local --driver process`)

- Skor **600.000** (i001–i006 terpecahkan, i007–i010 0), di atas baseline
  house line-guess 200.000. `passed: 1`, `answered: 10`.
- Wall: 18,4 dtk / 14,5 dtk dari 60 dtk (dua eksekusi). L1 regrade
  byte-identik (deterministik). Ukuran repo 25.904 byte.
- Set segar dari generator (varians antar-set): set A 400.000 (wall 16,8 dtk),
  set B 600.000 (wall 10,2 dtk). Puzzle 60×60+ belum terpecahkan oleh
  solver ini maupun solver referensi kit (gagal di 2M line-solve) — butuh
  teknik kelas SAT/CP yang di luar jangkauan sesi build ini.

## Status

Build v1+v2 selesai + terverifikasi. **Belum push, belum submit** — keduanya
hanya atas perintah eksplisit Ahmad setelah repo dibuat (repo harus dibuat
setelah kompetisi dibuka 2 Des 19:00 WIB).
