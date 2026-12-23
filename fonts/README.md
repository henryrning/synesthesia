# Fonts

The digits of the benchmark are drawn from strokes (no font). Letters, the marks beside a grid and part of the training pictures use
font files, looked for in this order: the folder named by `SYN_FONTS`, this folder, the system's font folders
(`common.font_file`). No font file is kept in the repository.

| file | used for | Debian / Ubuntu package | Red Hat package |
|---|---|---|---|
| `DejaVuSans-Bold.ttf` | letters of the benchmark and of training (`sans`), marks beside a grid | `fonts-dejavu-core` | `dejavu-sans-fonts` |
| `DejaVuSans.ttf` | labels of the scene pictures | `fonts-dejavu-core` | `dejavu-sans-fonts` |
| `DejaVuSansMono-Bold.ttf` | training pictures (`mono`) | `fonts-dejavu-core` | `dejavu-sans-mono-fonts` |
| `C059-Bold.otf`, `C059-Italic.otf` | training pictures (`school`, `schoolit`) | `fonts-urw-base35` | `urw-base35-c059-fonts` |
| `URWGothic-Book.otf` | training pictures (`thin`) | `fonts-urw-base35` | `urw-base35-gothic-fonts` |

The reported runs used DejaVu 2.37. `jobs/export_benchmark.sh` writes the benchmark's pictures without a model; a machine whose fonts
differ gives other pictures, so compare a few of them with the released ones before a model run.
