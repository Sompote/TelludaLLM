s/\{ ulong cm_a = (v_rd\d+); ushort cm_v; cm_v = \*\(device ushort\*\)\(H \+ cm_a\); (v_r\d+) = \(uint\)\(cm_v\); \} 
\s*\{ ulong cm_a = \(\1 \+ 0x2ul\); ushort cm_v; cm_v = \*\(device ushort\*\)\(H \+ cm_a\); (v_r\d+) = \(uint\)\(cm_v\); \} /{ ulong cm_a = $1; uint cm_w = as_type<uint>((ushort2)(*(device packed_ushort2*)(H + cm_a))); $2 = cm_w & 0xFFFFu; $3 = cm_w >> 16; }/g;
