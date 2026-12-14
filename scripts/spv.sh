#!/bin/bash
# Makes the programs for graphics chips that share the processor's memory. Needs glslc, on any machine; only after a change to src/radeon/*.comp.
cd "$(dirname "$0")/../src/radeon" || exit 1
c() { glslc --target-env=vulkan1.3 -O "${@:3}" "$1" -o "$2.spv" || exit 1; }
c share.comp mul; c share.comp up -DUP; c act.comp act
for b in 4 5 6; do c expert.comp gu$b -DBITS=$b; c expert.comp dn$b -DBITS=$b -DDOWN; done
wc -c *.spv
