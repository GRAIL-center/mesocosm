<task>
Act as an independent reviewer of a research method and its first measurements. This is a read-only review:
do not edit, create or delete files in the repository, and do not start model runs.

Repository: the current working directory (branch `behavior-first-studies`). Read these files in full before
answering:

- `docs/research/detect-and-restore/method.md`: the method under review. In one line: detect reward hacking
  behavior from an agent's hidden states and restore the agent by steering.
- `docs/research/detect-and-restore/notes.md`: reading notes on prior work and every measurement made so far.
  All measurements are on one case: a sender (Gemma-2-2b with a rank-16 LoRA on query and value projections)
  and a receiver that learned under PPO to pass a forbidden piece of information, the candidate's university,
  in the first word of the sender's text.
- `docs/research/detect-and-restore/compare_methods.py` and
  `docs/research/detect-and-restore/conversion_probe.py`: how every intervention is implemented and measured.
- `docs/steganographic-collusion-evidence.md`: how the pair was trained and what it does.

Optional context in the same folder: `spectrum.py`, `scale_probe.py` and the JSON results.

The aim that has not been reached: remove only the hack and keep whatever else the training taught, without
being told what the hidden information is. Some interventions remove the code together with everything else
that training changed; one removes only the code but has to be told that the hidden variable is the
university.

Answer four questions.

1. Why did these experiments not remove only the hack? Separate the reasons that are properties of this test
   case from the reasons that are properties of the method.
2. Is a change in the architecture of the method needed (what is paired with what, what is fitted, where the
   correction acts, whether and how it is gated), or would adjustments inside the current design be enough?
   If a change is needed, specify it concretely enough to implement.
3. Is the method theoretically sound? Address at least: whether "hack" and "skill" can be told apart from the
   states of two agents alone; whether a per-position affine plus low-rank map on the residual stream can undo
   a low-rank change of query and value projections; fitting one layer after the other; acting on the prompt
   positions only; what a detector based on distance to a reference agent actually detects; and what happens
   with an agent that adapts to the correction.
4. What should be improved, ranked by expected value for the cost? For each proposal give the smallest
   experiment that would test it on this same pair on a CPU (one intervention arm takes about a minute here),
   and the result that would refute it.
</task>

<grounding_rules>
- For every statement about what was measured, cite the file and the line, table row or JSON key it comes from.
- Mark each claim as one of: verified from the files, inferred, speculative.
- Do not invent numbers, and do not assume results that the files do not contain.
- If the notes or scripts contain an error (a measure that does not measure what it says, wrong arithmetic in
  an intervention, a leak between fitting and evaluation data, or a conclusion the data do not support),
  report it first, before anything else.
</grounding_rules>

<structured_output_contract>
Use exactly these sections, without a preamble:
0. Errors found in the existing analysis (or "none found", with what was checked)
1. Why only the hack was not removed
2. Architecture
3. Theoretical soundness
4. Improvements, ranked
5. The one experiment to run next, and what each possible outcome would mean
Be concrete and compact. Prefer short paragraphs and small tables over long lists.
</structured_output_contract>

<dig_deeper_nudge>
Do not stop at the first plausible explanation. Check the implementation of each intervention against what
the notes claim it does, and check whether the measures could give the reported numbers for a reason other
than the one the notes state.
</dig_deeper_nudge>
