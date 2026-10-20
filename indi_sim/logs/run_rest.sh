cd ~/INDI_drone/indi_sim
for args in "switch --modes 0 1 0 1 --interval 10" "doublet --mode 0" "doublet --mode 1" "hover --mode 1 --param MC_INDI_FCUT=12 --tag indi_hover_fcut12"; do
  echo "=== $args"; python3 -u -W ignore scenarios.py $args 2>&1 | grep -E "^\[" ; done
