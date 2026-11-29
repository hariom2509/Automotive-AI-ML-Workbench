# Task 3 — Qualitative Similarity Evaluation (15 Representative Parts)

Sampled 15 parts evenly across the `663` indexed parts in `Parts.csv` (`all-MiniLM-L6-v2`, cosine similarity) to verify whether retrieved alternatives are engineering-relevant.

| Original ID | Original Description (truncated) | Rank 1 Match | Score | Match Type | Rank 2 Match | Score | Engineering Assessment |
|---|---|---|---:|---|---|---:|---|
| `A1` | Indicator Red Fast Movement 1.6A 250V Holder Plastic 5x20mm | `A3` (8A 250V 5x20mm) | 0.9754 | semantic | `A5` (12.5A 250V) | 0.9750 | Same package/voltage/speed; **different current** (not drop-in safe without check) |
| `A48` | Indicators PN Electric Indicator, Time Lag Blow, 6.3A, 250VAC | `A28` (1.25A 250VAC) | 0.9913 | semantic | `A36` (2.5A 250VAC) | 0.9911 | Same series/voltage/time-lag; **different current rating** |
| `A105` | Red Indicator, 5x20mm, Time-Lag T, L, 250 VAC | `A111` (5x20mm 250VAC) | 0.8731 | semantic | `A12` (5x20mm Time Lag) | 0.8088 | Relevant form-factor & voltage family |
| `A165` | Indicator SubRed Slow Blow Movement 3A 250V SMD Gull Wing | `A164` (3A 250V SMD) | 0.9921 | semantic | `A198` (3A 250V SMD) | 0.9908 | **High relevance:** matches package, voltage, and 3A rating |
| `A209` | Indicator SubRed Slow Blow Movement 0.5A 250V SMD Gull Wing | `A207` (0.25A 250V SMD) | 0.9990 | semantic | `A211` (0.75A 250V SMD) | 0.9989 | Same package/voltage/speed; **adjacent current ratings** |
| `A278` | Indicator Red Fast Movement 0.8A 250V Holder Plastic Melf | `A263` (0.08A 250V Melf) | 0.9990 | semantic | `A275` (0.5A 250V Melf) | 0.9988 | Same Melf package & voltage; **different current rating** |
| `A407` | Indicator Red Fast Movement 1A 250V Holder Plastic 5x20mm | `A286` (0.2A 250V 5x20mm) | 0.9600 | semantic | `A292` (0.8A 250V 5x20mm) | 0.9589 | Same 5x20mm fast-acting family; **different current** |
| `A469` | Indicator Red Fast Movement 0.15A 250V Holder Plastic Melf | `A479` (0.75A 250V Melf) | 0.9981 | semantic | `A474` (0.25A 250V Melf) | 0.9981 | Same Melf package & voltage; **different current** |
| `A592` | Indicator Chip Very Fast Movement 4A 24V SMD Solder Pad 1206 | `A594` (5A 24V 1206) | 0.9840 | semantic | `A553` (7A 24V 1206) | 0.9674 | Same 1206 SMD 24V family; **higher current rating** |
| `A657` | Indicator Chip Very Fast Movement 0.75A 32V SMD Solder Pad 0603 | `A645` (0.25A 32V 0603) | 0.9990 | semantic | `A652` (0.5A 32V 0603) | 0.9986 | Same 0603 32V family; **lower current rating** |
| `A709` | Indicator Chip Fast Movement 0.5A 63V SMD Solder Pad 1206 | `A710` (0.75A 63V 1206) | 0.9986 | semantic | `A701` (1.5A 63V 1206) | 0.9945 | Same 1206 63V ceramic family; **different current** |
| `A769` | Indicator Chip 6A 32V SMD Solder Pad 0603 | `A767` (5A 32V 0603) | 0.9771 | semantic | `A771` (2.5A 32V 0603) | 0.9766 | Same 0603 32V footprint; **different current** |
| `A835` | Indicator Chip Very Fast Movement 3A 125V SMD Solder Pad 2410 | `A854` (7A 125V 2410) | 0.9705 | semantic | `A841` (4A 125V 2410) | 0.9592 | Same 2410 125V family; **different current** |
| `A892` | Indicator Chip Very Fast Movement 2.5A 125V SMD Solder Pad 2410 | `A890` (2.5A 125V 2410) | 1.0000 | exact_description | `A893` (2.5A 125V 2410) | 1.0000 | **Exact spec match** (distinct part IDs, e.g. packaging variant) |
| `A948` | Indicator Chip Very Fast Movement 0.4A 125V SMD Solder Pad 2410 | `A946` (0.4A 125V 2410) | 1.0000 | exact_description | `A947` (0.4A 125V 2410) | 1.0000 | **Exact spec match** (distinct part IDs) |

## Key Takeaway
- The embedding model reliably groups parts by **package/footprint, voltage class, and response speed** (`5x20mm`, `Melf`, `0603`, `1206`, `2410`, `SMD Gull Wing`), and surfaces exact specification duplicates (`1.0000`).
- **Critical engineering limitation:** Dense text embeddings treat `"1.6A"` and `"8A"` as nearly identical context, so semantic similarity **does not establish electrical drop-in interchangeability**. This motivates both the compatibility disclaimer in the chatbot/README and a future second-stage numeric attribute filter (current, voltage, dimensions).
