# bench_flags.sh: the embedded.py options of ONE group of the benchmark (5 tasks x digits | letters x easy | hard, 150 items a group: 3,000 items).
# Source it, then:  bench_flags <task> <digits|letters> <easy|hard>   ->   BA (the task and its question), BSA (the items), BV (version number of the labels).
#   figure   six shapes, whole symbols
#   path     7 x 7 grid, dead-end pieces
#   compose  7 x 7 grid with row marks; asks how many symbols of the third kind are inside OR outside the square (60% outside), with lures
#   trail    7 x 7 grid with row marks; asks for the number of moves of the route; digit way points 2 5 6 9, letter way points b d p q
#   tally    7 x 7 grid; asks for the row with the most targets AND its number of targets
# Items: ink rule 0.6 on data/ink_pairs_v3.json (letter trail: data/ink_pairs_v3_trail_letters.json), every ordered pair equally often;
# easy = --seed 0, two kinds of symbols; hard = --seed 2 --kinds 3.
bench_flags() {
  local t=$1 s=$2 l=$3 it=data/ink_pairs_v3.json
  case $t in figure)  BV=3; BA="--open --figures square triangle diamond cross circle rectangle --figures_name 6h --figure_variants rectangle=r31 diamond=dfill13 --whole_symbols";;
             path)    BV=3; BA="--task path --grid 7";;
             compose) BV=4; BA="--task compose --grid 7 --frame rows --compose_ask mix --compose_out_share 0.6 --compose_inside 2 7 --compose_lures";;
             trail)   BV=4; BA="--task trail --grid 7 --frame rows --trail_ask moves";;
             tally)   BV=5; BA="--task tally --grid 7 --tally_ask both";;
             *) echo "bench_flags: task figure | path | compose | trail | tally"; return 1;; esac
  [ $t = trail ] && [ $s = letters ] && it=data/ink_pairs_v3_trail_letters.json
  if [ $s = letters ]; then BSA="--set letters"; else BSA="--set digits9"; [ $t = trail ] && BSA="$BSA --trail_way 2 5 6 9"; fi
  BSA="$BSA --min_ink 0.6 --ink_table $it --even_pairs --n_items 150"
  if [ $l = hard ]; then BSA="$BSA --seed 2 --kinds 3"; else BSA="$BSA --seed 0"; fi
}
