#!/usr/bin/env bash
# Download all public inputs and record SHA256 checksums.
#  - PhysioNet "Minute level step counts and physical activity data from NHANES 2011-2014" v1.0.3 (CC0)
#  - CDC NHANES 2011-2014 questionnaire/exam files (public domain)
#  - CDC NHANES 2005-2006 hip-worn accelerometer minute file with step counts (external device/protocol)
set -euo pipefail
cd "$(dirname "$0")/../.."
RAW=data/raw
mkdir -p $RAW/physionet $RAW/cdc
PN=https://physionet.org/files/minute-level-step-count-nhanes/1.0.3
for f in subject-info.csv data_README.md SHA256SUMS.txt LICENSE.txt; do
  [[ -s $RAW/physionet/$f ]] || curl -sSfL -o $RAW/physionet/$f $PN/$f
done
for v in scsslsteps PAXPREDM PAXFLGSM troianowear vsrevsteps PAXMTSM; do
  f=nhanes_1440_$v.csv.xz
  [[ -s $RAW/physionet/$f ]] || curl -sSfL -o $RAW/physionet/$f $PN/csv/$f
done
# verify against the PhysioNet checksum list
( cd $RAW/physionet && grep -E "subject-info.csv|csv/nhanes_1440_(scsslsteps|PAXPREDM|PAXFLGSM|troianowear|vsrevsteps|PAXMTSM)" SHA256SUMS.txt \
    | sed 's# csv/# #' | sha256sum -c - )

CDC=https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public
get() {  # year-begin, file
  local y=$1 f=$2
  [[ -s $RAW/cdc/$f.xpt ]] || curl -sSfL -A "Mozilla/5.0" -o $RAW/cdc/$f.xpt "$CDC/$y/DataFiles/$f.xpt"
}
for f in DEMO_G BMX_G HSQ_G PAQ_G PAXHD_G; do get 2011 $f; done
for f in DEMO_H BMX_H HSQ_H PAQ_H PAXHD_H; do get 2013 $f; done
for f in DEMO_D BMX_D HSQ_D PAQ_D; do get 2005 $f; done
# 2005-2006 hip ActiGraph minute-level file (includes PAXSTEP)
[[ -s $RAW/cdc/paxraw_d.zip ]] || curl -sSfL -A "Mozilla/5.0" -o $RAW/cdc/paxraw_d.zip "$CDC/2005/DataFiles/paxraw_d.zip"
( cd $RAW && find . -type f ! -name SHA256_local.txt -print0 | sort -z | xargs -0 sha256sum > SHA256_local.txt )
echo "download complete"
