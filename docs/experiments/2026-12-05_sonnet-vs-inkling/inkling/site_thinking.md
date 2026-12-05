The user wants a simple static presentation website for Inkwell, a single self-contained HTML file, inline CSS, no external resources. Only information from README. Every number on the page must appear in the README. Reply with only the complete HTML file.

I need to design a nice presentation site summarizing Inkwell. Must include only facts from README. Let me pick sections: hero, why, modes, benchmarks table, llama.cpp comparison, at a glance, how it works, limitations, acknowledgements/license.

Numbers to use carefully — all must appear verbatim in README. Let me list some safe numbers: 16 GB, 65,536 tokens (precise default ctx), 204,800 (fast default ctx), 49,152, 262,144, 393,216, 327,680, 128K, 7.9 s, 139.9 s, 16.1 s, 97.28%, +0.0011, 95.92%, +0.0057, 11.1 GiB, 14.3 GiB, 11.7 GB, 15.6 GB, 8.5 GB, 22.9 GB, 17.6 GB, 12.0 GiB?, etc.

Careful: "131,072", "130,676" etc fine.

Let me be careful with claims like "24-36% faster" — appears in README ("24-36% faster" under At a glance; also "24-36%"? It says "reads prompts 24-36% faster and generates 19-40% faster"). Yes.

Design: dark elegant, serif headings, inkwell-themed palette (deep ink blue, parchment, gold accent). Static single page with sections, anchor nav. No external fonts.

Let me write the HTML. Keep tables small. Use semantic markup. No JS needed (static); maybe tiny JS not needed. Keep it simple.

Sections:
1. Hero: Inkwell — tagline, badges (RTX 50 16GB, Inkling-2-Mini, MIT).
2. At a glance (bullet list).
3. Why it exists.
4. Modes (precise/fast/ultra-fast cards with file, size, VRAM, fits).
5. The comparison table vs llama.cpp (subset).
6. Day-long session table? Could include one. Keep simpler: maybe include total times row. The table from README: total row: Inkwell 8-bit 578 s (9.6 min), llama.cpp 8-bit 1,106 s (18.4 min), Inkwell 4-bit 511 s (8.5 min), llama.cpp 4-bit 1,099 s (18.3 min). Good to include as "A day in the life".
7. Long context & disk cache.
8. Teaching console briefly.
9. Design/how it works brief.
10. Validation & limitations.
11. Footer with acknowledgements/license.

Keep CSS clean. Ensure all numbers present in README verbatim. Phrases like "24 layers of which layers 6-17 run three times per token (48 layer visits)" fine. "3.4B active, 128 experts, top-8" fine. "26.4B" fine. "423-429 GB/s" fine. "25-token prompt median KL 0.0012" fine. "21 of 21" fine. "0.97 GiB" etc.

Double-check each number I use:
- 16 GB ✓
- 65,536 ✓
- 204,800 ✓
- 49,152 ✓
- 262,144 ✓
- 393,216 ✓
- 327,680 ✓
- 128K ✓ (uses "128K-token")
- 7.9 s ✓
- 139.9 / 139.6 ✓
- 16.1 / 16.5 ✓
- 0.71 s (measurement 6) — README says "130,657 tokens restored in 0.71 s" and also "restored in 0.7 s". Both appear. Use 0.7 s.
- 3.04 GB / 2.73 GB ✓
- 97.28% ✓ / +0.0011 ✓
- 95.92% ✓ / +0.0057 (fast file, quality) — README says "the 3-bit fast file 95.92% and +0.0057" ✓. Also the modes table says 95.92% +0.0059 for fast mode mixed memory. Both appear; use "95.92% / +0.0059" in benchmarks table and "95.92% / +0.0057" elsewhere? Might confuse; just use benchmark table values: precise 97.24% +0.0019, fast 95.92% +0.0059, ultra-fast 92.24% +0.0267 (mixed memory 32K). And quality: precise 97.28%/+0.0011 with 16-bit memory. Both appear. Fine.
- 92.26% ultra-fast file (16-bit memory) ✓
- 11.1 GiB / 14.3 GiB ✓
- 97.28% precision
- 34%/31% etc — maybe use "24-36% faster reads, 19-40% faster generation" ✓
- 130,676-token conversation? The day-table uses 131,072 and 130,676. Fine.
- 578 s (9.6 min), 1,106 s (18.4 min), 754 s (12.6 min), 511 s (8.5 min), 1,099 s (18.3 min), 740 s (12.3 min) ✓ all appear.
- 8-bit 409/29.9, mixed 921/48.8, 4-bit 923/50.5 at 256K ✓
- tokens/s examples: 1,864/70.8 8-bit 32K ✓; 1,321/52.7 8-bit 128K ✓; 409/29.9 256K ✓; 1,869/71.5 ✓; 1,461/60.3 ✓; 923/50.5 ✓; 1,864/70.8, 1,458/59.0, 921/48.8 mixed ✓; llama.cpp 1,389/57.6, 1,068/42.6, 60/3.8, 1,428/58.4, 1,075/43.0, 693/30.1 ✓; precise file 811/44.8 vs 1,336/49.2 ✓; 1,554/72.4 ultra-fast prompt/gen? README says ultra-fast 1,554 tokens/s prompt, 72.4 generation ✓ (in benchmarks table "1,554 tokens/s | 72.4 tokens/s").
- 24 layers, 48 visits, 8 global, 40 sliding ✓
- 1,024 window ✓
- 420 GB/s estimate vs measured 423-429 ✓
- 25-token, KL 0.0012 / 0.014 ✓
- 9 of 9, 12 of 12, 21 of 21 ✓
- 26.4B, 3.4B active, 128 experts, top-8, 16-bit... ✓
- 15.6 GB, 11.7 GB, 8.5 GB, 17.6 GB, 22.9 GB, 19.5 GB (official weights), 17.6 GB template ✓
- Rust? maybe mention Apache? No. License MIT ✓.
- 1,024 or 2,048 chunk ✓ (512, 1,024, 2,048)
- 8,192 tokens latest at 8 bits ✓
- 4 KB per token? "40 × (1,024 + chunk) × 4 KB" — fine, maybe skip.

Keep it reasonably compact. Write the code now.

Styling: dark slate background (#0e141c), parchment text (#e8e2d5), accent gold (#d4a24e), headings serif. Cards. Tables with subtle borders. Simple anchor nav with backdrop blur.

Let me write it.