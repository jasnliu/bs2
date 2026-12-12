# Development experiments

These are selection data, not independent final results. The first series has 182 WJD notes; the expanded series adds 65 on Brown/Jordu and has 247. Do not compare raw counts across different denominators. Deliveries are estimated from block arrival plus measured computation and queues (no microphone). Rest extras are conservatively away from annotated sounding spans, not audited source labels.

| Run | Joint | Extras | Misses | Correct / pitch-matched | Rest extras | Correct repeats | Input-to-decision & compute median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| [dev1-peak](../runs/dev1-peak/summary.json) | 61/182 | 211 | 46 | 61/136 | 105 | 5/19 | 52/79 |
| [dev1-comb](../runs/dev1-comb/summary.json) | 118/182 | 238 | 18 | 118/164 | 146 | 7/19 | 47/79 |
| [dev1-voice](../runs/dev1-voice/summary.json) | 119/182 | 232 | 19 | 119/163 | 138 | 7/19 | 47/77 |
| [dev1-slow](../runs/dev1-slow/summary.json) | 125/182 | 204 | 20 | 125/162 | 131 | 8/19 | 138/166 |
| [dev1-net](../runs/dev1-net/summary.json) | 110/182 | 316 | 20 | 110/162 | 152 | 8/19 | 69/106 |
| [dev1-net-slow](../runs/dev1-net-slow/summary.json) | 106/182 | 250 | 22 | 106/160 | 120 | 10/19 | 161/203 |
| [dev2-gm](../runs/dev2-gm/summary.json) | 111/182 | 208 | 26 | 111/156 | 95 | 8/19 | 54/87 |
| [dev2-gm-slow](../runs/dev2-gm-slow/summary.json) | 119/182 | 146 | 26 | 119/156 | 64 | 9/19 | 169/207 |
| [dev3-real](../runs/dev3-real/summary.json) | 121/182 | 296 | 14 | 121/168 | 149 | 11/19 | 53/85 |
| [dev3-real-slow](../runs/dev3-real-slow/summary.json) | 125/182 | 177 | 20 | 125/162 | 93 | 10/19 | 169/201 |
| [dev4-voice](../runs/dev4-voice/summary.json) | 172/247 | 243 | 25 | 172/222 | 147 | 9/22 | 47/76 |
| [dev4-slow](../runs/dev4-slow/summary.json) | 177/247 | 217 | 27 | 177/220 | 142 | 10/22 | 138/166 |
| [dev4-samba](../runs/dev4-samba/summary.json) | 152/247 | 320 | 36 | 152/211 | 183 | 10/22 | 51/88 |
| [dev4-samba-slow](../runs/dev4-samba-slow/summary.json) | 163/247 | 190 | 41 | 163/206 | 108 | 12/22 | 166/199 |
| [dev4-blend](../runs/dev4-blend/summary.json) | 173/247 | 167 | 33 | 173/214 | 92 | 13/22 | 62/94 |
| [dev4-focus](../runs/dev4-focus/summary.json) | 165/247 | 95 | 46 | 165/201 | 27 | 11/22 | 68/102 |
| [dev5-scene](../runs/dev5-scene/summary.json) | 144/247 | 152 | 54 | 144/193 | 79 | 7/22 | 47/81 |
| [dev5-scene-hybrid](../runs/dev5-scene-hybrid/summary.json) | 160/247 | 142 | 45 | 160/202 | 76 | 10/22 | 47/81 |
| [dev5-scene-edge](../runs/dev5-scene-edge/summary.json) | 159/247 | 142 | 45 | 159/202 | 76 | 9/22 | 47/81 |
| [dev5-scene-slow](../runs/dev5-scene-slow/summary.json) | 152/247 | 116 | 56 | 152/191 | 62 | 7/22 | 162/197 |
| [dev6-ridge](../runs/dev6-ridge/summary.json) | 165/247 | 210 | 33 | 165/214 | 107 | 9/22 | 64/94 |
| [dev6-ridge-tight](../runs/dev6-ridge-tight/summary.json) | 163/247 | 180 | 35 | 163/212 | 85 | 9/22 | 65/97 |
| [dev6-ridge-slow](../runs/dev6-ridge-slow/summary.json) | 168/247 | 161 | 32 | 168/215 | 79 | 11/22 | 156/188 |
| [dev7-line](../runs/dev7-line/summary.json) | 173/247 | 145 | 29 | 173/218 | 58 | 11/22 | 54/91 |
| [dev7-line-open](../runs/dev7-line-open/summary.json) | 170/247 | 178 | 26 | 170/221 | 81 | 11/22 | 52/86 |
| [dev7-line-slow](../runs/dev7-line-slow/summary.json) | 171/247 | 110 | 35 | 171/212 | 38 | 10/22 | 158/197 |
| [dev8-band](../runs/dev8-band/summary.json) | 167/247 | 198 | 26 | 167/221 | 96 | 11/22 | 54/90 |
| [dev8-band-slow](../runs/dev8-band-slow/summary.json) | 164/247 | 158 | 35 | 164/212 | 73 | 10/22 | 158/196 |
| [dev9b-attack](../runs/dev9b-attack/summary.json) | 172/247 | 198 | 23 | 172/224 | 78 | 11/22 | 53/90 |
| [dev9b-attack-slow](../runs/dev9b-attack-slow/summary.json) | 173/247 | 164 | 26 | 173/221 | 58 | 10/22 | 157/193 |
| [dev10-swift](../runs/dev10-swift/summary.json) | 168/247 | 186 | 26 | 168/221 | 69 | 10/22 | 45/83 |
| [dev10-stem](../runs/dev10-stem/summary.json) | 173/247 | 138 | 26 | 173/221 | 46 | 11/22 | 56/93 |
| [dev10-stem-open](../runs/dev10-stem-open/summary.json) | 171/247 | 163 | 24 | 171/223 | 67 | 11/22 | 53/86 |
| [dev10-attack-stem](../runs/dev10-attack-stem/summary.json) | 168/247 | 173 | 25 | 168/222 | 58 | 9/22 | 55/91 |
| [dev10-swift-stem](../runs/dev10-swift-stem/summary.json) | 166/247 | 176 | 28 | 166/219 | 57 | 11/22 | 48/85 |
| [dev11-concert](../runs/dev11-concert/summary.json) | 168/247 | 178 | 26 | 168/221 | 70 | 11/22 | 55/93 |
| [dev11-concert-fast](../runs/dev11-concert-fast/summary.json) | 167/247 | 184 | 25 | 167/222 | 71 | 11/22 | 47/86 |
| [dev11-concert-slow](../runs/dev11-concert-slow/summary.json) | 169/247 | 140 | 35 | 169/212 | 48 | 11/22 | 158/196 |
| [dev12-tuned](../runs/dev12-tuned/summary.json) | 185/247 | 187 | 25 | 185/222 | 72 | 13/22 | 55/94 |
| [dev12-tuned-fast](../runs/dev12-tuned-fast/summary.json) | 183/247 | 191 | 23 | 183/224 | 73 | 13/22 | 46/86 |
| [dev12-tuned-slow](../runs/dev12-tuned-slow/summary.json) | 184/247 | 148 | 34 | 184/213 | 50 | 13/22 | 158/196 |
| [dev13-select](../runs/dev13-select/summary.json) | 187/247 | 166 | 28 | 187/219 | 61 | 13/22 | 56/94 |
| [dev13-select-fast](../runs/dev13-select-fast/summary.json) | 183/247 | 175 | 29 | 183/218 | 61 | 13/22 | 49/86 |
| [dev13-select-slow](../runs/dev13-select-slow/summary.json) | 181/247 | 137 | 38 | 181/209 | 45 | 12/22 | 159/197 |
| [dev-hs2-line](../runs/dev-hs2-line/summary.json) | 171/247 | 180 | 27 | 171/220 | 87 | 11/22 | 99/181 |

## Non-horn tradeoffs

Each cell: joint / denominator, plus extras; p95 delivery in ms. Different conditions for the same bass notes are not independent takes.

| Profile | Guitar with comp | Bass clean | Bass with comp and kit |
|---|---|---|---|
| blend | 39/43, +27; 91 ms | 14/104, +44; 119 ms | 41/104, +110; 111 ms |
| focus | 37/43, +16; 109 ms | 0/104, +0; n/a ms | 7/104, +36; 114 ms |
| scene | 32/43, +23; 84 ms | 14/104, +37; 106 ms | 0/104, +37; 100 ms |
| scene-hybrid | 34/43, +20; 89 ms | 14/104, +32; 106 ms | 0/104, +31; 82 ms |
| ridge | 38/43, +46; 92 ms | 89/104, +127; 118 ms | 36/104, +165; 115 ms |
| ridge-tight | 37/43, +42; 97 ms | 83/104, +126; 117 ms | 24/104, +119; 114 ms |
| ridge-slow | 37/43, +37; 185 ms | 88/104, +126; 209 ms | 37/104, +126; 207 ms |
| line | 37/43, +26; 97 ms | 95/104, +20; 122 ms | 39/104, +49; 136 ms |
| line-open | 38/43, +28; 105 ms | 96/104, +28; 114 ms | 60/104, +71; 136 ms |
| line-slow | 36/43, +22; 185 ms | 93/104, +21; 226 ms | 37/104, +32; 247 ms |
| band | 37/43, +26; 97 ms | 71/104, +85; 85 ms | 57/104, +152; 96 ms |
| band-slow | 36/43, +22; 185 ms | 89/104, +69; 197 ms | 73/104, +118; 207 ms |
| attack | 35/43, +34; 80 ms | 94/104, +28; 115 ms | 63/104, +58; 132 ms |
| attack-slow | 35/43, +29; 183 ms | 94/104, +23; 218 ms | 57/104, +42; 246 ms |
| swift | 34/43, +32; 87 ms | 95/104, +31; 112 ms | 55/104, +62; 120 ms |
| stem | 36/43, +30; 107 ms | 95/104, +23; 118 ms | 45/104, +55; 139 ms |
| stem-open | 36/43, +34; 90 ms | 96/104, +31; 113 ms | 62/104, +80; 126 ms |
| attack-stem | 33/43, +38; 91 ms | 94/104, +30; 112 ms | 66/104, +60; 127 ms |
| swift-stem | 32/43, +38; 89 ms | 95/104, +31; 109 ms | 61/104, +62; 124 ms |
| concert | 34/43, +31; 96 ms | 93/104, +28; 114 ms | 67/104, +66; 127 ms |
| concert-fast | 34/43, +32; 96 ms | 95/104, +31; 107 ms | 65/104, +73; 124 ms |
| concert-slow | 33/43, +25; 185 ms | 93/104, +26; 218 ms | 67/104, +49; 228 ms |
| tuned | 34/43, +31; 96 ms | 95/104, +28; 113 ms | 67/104, +66; 126 ms |
| tuned-fast | 34/43, +32; 95 ms | 96/104, +29; 107 ms | 65/104, +73; 123 ms |
| tuned-slow | 33/43, +25; 184 ms | 95/104, +26; 218 ms | 66/104, +49; 227 ms |
| select | 35/43, +29; 95 ms | 95/104, +28; 116 ms | 66/104, +59; 134 ms |
| select-fast | 34/43, +31; 96 ms | 96/104, +28; 110 ms | 61/104, +63; 125 ms |
| select-slow | 33/43, +23; 181 ms | 95/104, +24; 218 ms | 65/104, +41; 238 ms |
