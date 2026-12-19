#!/bin/bash -l
#SBATCH --job-name=benchA40-freq
#SBATCH --nodes=1
#SBATCH --gres=gpu:a40:1
#SBATCH --time=24:00:00

if [ $# -ne 1 ]; then
	echo "Usage: $0 comment-string"
	exit 1
fi

echo "Saving bench log also to log file ..."
echo "Please be patient ..."
exec > >( tee amber24-bench-`date +%Y%m%d`-`hostname -s`-$1.$$.log) 2>&1

# save script for reference :)
echo "### This is $0"
cat $0

echo "Start: `date`  / `date +%s`"

echo "########################################"

# alex
module load amber/24p02-at24p05-gnu-cuda12.4  

RESULT=$1
mkdir -p "$RESULT"

export CUDA_VISIBLE_DEVICES=0
nvidia-smi -i $CUDA_VISIBLE_DEVICES

for ((J=210; J<=1799; J+=60)); do
if (( J > 1740)); then
  echo "edge case for over 1740"
  J=1740
fi
# === PARSE GPU CLOCK SETTINGS ===
GPU_MEM_CLOCK="7251"
GPU_GRAPHICS_CLOCK="$J"
FREQ_TAG="7251,$J"

# === SET GPU CLOCKS ===  
echo "SETTING GPU CLOCKS TO GRAPHICS=$GPU_GRAPHICS_CLOCK"
sudo /usr/bin/nvidia-smi --lock-gpu-clocks="$GPU_GRAPHICS_CLOCK,$GPU_GRAPHICS_CLOCK"

OUTDIR=$FREQ_TAG
mkdir -p "$1/$OUTDIR"

for i in Cellulose JAC STMV FactorIX; do
	for n in NPT NVE; do

nvidia-smi -i $CUDA_VISIBLE_DEVICES --loop-ms=100 --query-gpu=timestamp,power.draw,utilization.gpu --format=csv > $RESULT/$OUTDIR/${i}_${n}_${FREQ_TAG}_powerlog.csv & POWER_PID=$!

echo "!!!! SMT IST AKTIV! ALSO NUR 8 PHYSIKALISCHE KERNE !!!!"

pmemd.cuda -O -i PME/${i}_production_${n}_4fs/mdin.GPU -o "$RESULT/$OUTDIR/${i}_${n}_$1.$$".mdout -p PME/Topologies/$i.prmtop -c PME/Coordinates/$i.inpcrd

echo "End: `date`  / `date +%s`"

kill $POWER_PID
	done
done

for i in TRPCage myoglobin nucleosome; do 

nvidia-smi -i $CUDA_VISIBLE_DEVICES --loop-ms=100 --query-gpu=timestamp,power.draw,utilization.gpu --format=csv > $RESULT/$OUTDIR/${i}_${FREQ_TAG}_powerlog.csv & POWER_PID=$!

echo "!!!! SMT ist aktiv! Also nur 8 physikalische Kerne !!!!"

pmemd.cuda -O -i GB/$i/mdin.GPU -o "$RESULT/$OUTDIR/${i}_$1.$$".mdout -p GB/$i/prmtop -c GB/$i/inpcrd

echo "End: `date`  / `date +%s`"

kill $POWER_PID

done
done 
