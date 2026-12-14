#!/bin/zsh
# print AMD GPU core clock (MHz), power (W), temperature (C), activity (%) and CPU speed limit every second
while true; do
  s=$(ioreg -r -d 1 -w 0 -c AMDRadeonX6000_AMDNavi14GraphicsAccelerator | grep PerformanceStatistics | head -1)
  g(){ echo "$s" | grep -oE "\"$1\"=[0-9]+" | head -1 | cut -d= -f2; }
  echo "$(date +%T) clk=$(g 'Core Clock\(MHz\)') mem=$(g 'Memory Clock\(MHz\)') W=$(g 'Total Power\(W\)') T=$(g 'Temperature\(C\)') act=$(g 'GPU Activity\(%\)') cpu=$(pmset -g therm | awk '/CPU_Speed_Limit/{print $3}')"
  sleep 1
done
