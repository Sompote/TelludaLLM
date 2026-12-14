s/cm_v = \(ushort\)\(\(\*\(device uint\*\)\(\(H \+ cm_a\) - \(cm_a & 3ul\)\) >> \(\(uint\)\(cm_a & 2ul\) \* 8u\)\) & 0xFFFFu\);/cm_v = *(device ushort*)(H + cm_a);/g;
