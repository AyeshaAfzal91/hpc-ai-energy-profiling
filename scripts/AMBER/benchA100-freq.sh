#!/bin/bash -l
#SBATCH --job-name=benchA100-freq
#SBATCH --reservation=powerbench-A100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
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

#cat /proc/cpuinfo

RESULT=$1
mkdir -p "$RESULT"

export CUDA_VISIBLE_DEVICES=0
nvidia-smi -i $CUDA_VISIBLE_DEVICES

for ((J=210; J<=1410; J+=60)); do

# === PARSE GPU CLOCK SETTINGS ===
#A100 only supports 1215
GPU_MEM_CLOCK="1215"
GPU_GRAPHICS_CLOCK="$J"
FREQ_TAG="1215,$J"

# === SET GPU CLOCKS ===  
echo "SETTING GPU CLOCKS TO MEM=$GPU_MEM_CLOCK, GRAPHICS=$GPU_GRAPHICS_CLOCK"
sudo /usr/bin/nvidia-smi --lock-gpu-clocks="$GPU_GRAPHICS_CLOCK,$GPU_GRAPHICS_CLOCK"



OUTDIR=$FREQ_TAG
mkdir -p "$1/$OUTDIR"

for i in Cellulose JAC STMV FactorIX; do
	for n in NPT NVE; do

nvidia-smi -i $CUDA_VISIBLE_DEVICES --loop-ms=100 --query-gpu=timestamp,power.draw,utilization.gpu --format=csv > $RESULT/$OUTDIR/${i}_${n}_${FREQ_TAG}_powerlog.csv & POWER_PID=$!

pmemd.cuda -O -i PME/${i}_production_${n}_4fs/mdin.GPU -o "$RESULT/$OUTDIR/${i}_${n}_$1.$$".mdout -p PME/Topologies/$i.prmtop -c PME/Coordinates/$i.inpcrd

echo "End: `date`  / `date +%s`"

kill $POWER_PID
	done
done

for i in TRPCage myoglobin nucleosome; do 

nvidia-smi -i $CUDA_VISIBLE_DEVICES --loop-ms=100 --query-gpu=timestamp,power.draw,utilization.gpu --format=csv > $RESULT/$OUTDIR/${i}_${FREQ_TAG}_powerlog.csv & POWER_PID=$!

pmemd.cuda -O -i GB/$i/mdin.GPU -o "$RESULT/$OUTDIR/${i}_$1.$$".mdout -p GB/$i/prmtop -c GB/$i/inpcrd

echo "End: `date`  / `date +%s`"

kill $POWER_PID

done
done 
