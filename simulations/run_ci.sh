#!/bin/bash
# Per-profile output for the confidence intervals of Table 1 and Section 6 (same seeds as run_exp.sh).
mkdir -p perprofile
DUMP=1 ./sim exact 4 3 1.0 6000 0 11 8 20 > perprofile/x43.csv 2> perprofile/x43.dump &
DUMP=1 ./sim exact 5 4 1.0 3000 0 12 8 20 > perprofile/x54.csv 2> perprofile/x54.dump &
DUMP=1 ./sim exact 6 5 1.0 800 0 13 8 20 > perprofile/x65.csv 2> perprofile/x65.dump &
DUMP=1 ./sim exact 7 6 1.0 200 0 14 8 10 > perprofile/x76.csv 2> perprofile/x76.dump &
DUMP=1 ./sim exact 8 7 1.0 40 0 15 8 5 > perprofile/x87.csv 2> perprofile/x87.dump &
wait
DUMP=1 ./sim mc 21 20 1.0 300 4000 120 8 > perprofile/mc20.csv 2> perprofile/mc20.dump &
DUMP=1 ./sim mc 51 50 1.0 80 1000 250 8 > perprofile/mc50.csv 2> perprofile/mc50.dump &
DUMP=1 ./sim mc 101 100 1.0 80 1000 300 8 > perprofile/mc100.csv 2> perprofile/mc100.dump &
wait
python3 ci.py
