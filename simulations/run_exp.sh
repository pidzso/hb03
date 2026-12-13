#!/bin/bash
# E1: exact small markets
( for phi in 1.0 0.8 0.6 0.4; do
    ./sim exact 4 3 $phi 6000 0 11 8 20
    ./sim exact 5 4 $phi 3000 0 12 8 20
    ./sim exact 6 5 $phi 800 0 13 8 20
    ./sim exact 7 6 $phi 200 0 14 8 10
  done > E1.csv
  for phi in 1.0 0.6; do ./sim exact 8 7 $phi 40 0 15 8 5; done >> E1.csv ) &
# E2 + E3: Monte Carlo
( for phi in 1.0 0.9 0.8 0.6 0.4 0.2; do
    for m in 4 6 8 10 15 20 30; do ./sim mc $((m+1)) $m $phi 300 4000 $((100+m)) 8; done
    for m in 50 100; do ./sim mc $((m+1)) $m $phi 80 1000 $((200+m)) 8; done
  done > E2.csv
  for phi in 1.0 0.8; do
    for n in 11 12 13 15 20 30 40; do ./sim mc $n 10 $phi 300 4000 $((300+n)) 8; done
    for n in 21 22 25 30 40 60; do ./sim mc $n 20 $phi 200 3000 $((400+n)) 8; done
  done > E3.csv
  for K in 0 1 2 4 8 16 32 64; do ./sim mc 21 20 1.0 200 3000 500 $K; ./sim mc 21 20 0.8 200 3000 501 $K; done > E4.csv ) &
wait
echo ALLDONE > done.flag
