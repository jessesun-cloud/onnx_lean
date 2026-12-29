# PASS_REGISTRY for onnx_lean 0.1.8 (mirror of the live inlined PASS_REGISTRY in onnx_lean.py 0.1.8;
# base table built from onnx_lean.py 0.1.3, md5 e6eeeb0514d66513980cc33b1b4e15e3, row 86 added 0.1.8)
# One row per call site, in source execution order. Table only; dispatch not rewired.

_E, _F, _L = "early", "fold", "late"
_T, _H = "transform", "housekeeping"


def _r(order, stage, fn, label, category, kind, guard, notes=""):
    return dict(stage=stage, order=order, fn=fn, label=label, category=category,
                kind=kind, guard=guard, notes=notes)


PASS_REGISTRY = [
    # ---------------------------------------------------------------- early
    _r(1, _E, "castelim_pass", "castelim", "castelim", _T, "args.castelim",
       "src L7041; args.castelim normalized to not args.no_castelim; prints 'no-op casts' + 'castelim' lines"),
    _r(2, _E, "drop_noop_casts", "no-op casts", None, _H, "not args.castelim",
       "src L7045; else-branch of the castelim guard (castelim-off fallback)"),
    _r(3, _E, "fold_batchnorm", "fold-batchnorm", "fold-batchnorm", _T, "ternary args.no_fold_batchnorm",
       "src L7046; 0 if args.no_fold_batchnorm else fold_batchnorm(gr) inside print; audit shows guards=[] (walker misses ternary)"),
    _r(4, _E, "drop_feature_casts", "drop-feature-casts", "castelim", _T, "args.drop_feature_casts",
       "src L7048; normalized to not args.no_drop_feature_casts"),
    _r(5, _E, "fold_attn_mask", "fold-attn-mask", "fold-attn-mask", _T, "args.fold_attn_mask",
       "src L7053; normalized to not args.no_fold_attn_mask"),
    _r(7, _E, "transpose_through_unary", "transpose-through-unary", "collapse-transposes", _T,
       "not args.no_transpose_through_unary", "src L7058"),
    _r(8, _E, "concat_through_unsqueeze", "concat-through-unsqueeze", "broadcast-concat", _T,
       "not args.no_broadcast_concat and not args.no_concat_through_unsqueeze",
       "src L7061; double guard (outer no_broadcast_concat, inner no_concat_through_unsqueeze)"),
    _r(9, _E, "broadcast_concat", "broadcast-concat", "broadcast-concat", _T, "not args.no_broadcast_concat",
       "src L7062; same outer guard as concat_through_unsqueeze"),
    _r(10, _E, "affine_before_transpose", "affine-before-transpose", "collapse-layout-chains", _T,
       "args.affine_before_transpose", "src L7064; normalized to not args.no_affine_before_transpose"),
    _r(11, _E, "project_points_direct", "project-points-direct", "project-points-direct", _T,
       "not args.no_project_points_direct", "src L7066"),
    _r(12, _E, "rescale_projection_gemms", "rescale-projection-gemms", "project-points-direct", _T, "always",
       "src L7067; originally switchless (* in proposal cat 9)"),
    _r(13, _E, "drop_identity", "drop-identity", "drop-identity", _T, "not args.no_drop_identity", "src L7069"),
    _r(14, _E, "expand_to_matmul", "expand-to-matmul", "merge-parallel-matmul", _T, "not args.no_expand_to_matmul",
       "src L7071"),
    _r(15, _E, "split_osa_concat", "split-osa-concat", "broadcast-concat", _T, "args.split_osa_concat",
       "src L7073; normalized to not args.no_split_osa_concat"),
    _r(16, _E, "qdq_convs", "qdq-fpn", None, _T, "args.qdq_fpn",
       "src L7077; opt-in option (json path); NOT in proposal section-2 table -> category UNCLASSIFIED (None)"),
    _r(17, _E, "qdq_tensor", "qdq-value", None, _T, "args.qdq_value",
       "src L7081; opt-in option (name=path); NOT in proposal section-2 table -> category UNCLASSIFIED (None)"),
    _r(18, _E, "cse_layout", "cse-before-merge", "cse-before-merge", _T, "not args.no_cse_before_merge",
       "src L7084; NOTE cse_layout is ALSO called unguarded at L7118 in the (name, fn) loop with cse_generic and "
       "eliminate_nops (2-tuples, invisible to the audit); rows for those L7118 calls were added by subtask 1B (orders 45-47)"),
    # mid-table: (skip_flag, label, fn) tuples, src L7085-7113; pass runs when the flag expr is falsy
    _r(19, _E, "eliminate_dropout", "eliminate-dropout", "drop-identity", _T, "table args.no_eliminate_dropout",
       "mid-table tuple 1/25 (src L7085); SKIP flag semantics: runs when not (flag)"),
    _r(20, _E, "add_sub_zero", "add-sub-zero", "arith-identities", _T, "table args.no_add_sub_zero",
       "mid-table tuple 2/25"),
    _r(21, _E, "fold_cast_roundtrip", "fold-cast-roundtrip", "castelim", _T, "table args.no_fold_cast_roundtrip",
       "mid-table tuple 3/25"),
    _r(22, _E, "fold_transpose_sandwich", "fold-transpose-sandwich", "collapse-transposes", _T,
       "table args.no_fold_transpose_sandwich", "mid-table tuple 4/25"),
    _r(23, _E, "softmax_last_axis", "softmax-last-axis", "fold-softmax-consumer", _T,
       "table args.no_softmax_last_axis", "mid-table tuple 5/25"),
    _r(24, _E, "fold_shape_reshape", "fold-shape-reshape", "fold-shape-reshape", _T,
       "table args.no_fold_shape_reshape", "mid-table tuple 6/25"),
    _r(25, _E, "merge_sibling_slices", "merge-sibling-slices", "merge-slices", _T,
       "table args.no_merge_sibling_slices", "mid-table tuple 7/25"),
    _r(26, _E, "fold_softmax_consumer", "fold-softmax-consumer", "fold-softmax-consumer", _T,
       "table args.no_fold_softmax_consumer", "mid-table tuple 8/25"),
    _r(27, _E, "fold_static_gather", "fold-static-gather", "constelim", _T, "table args.no_static_gather",
       "mid-table tuple 9/25; flag is no_static_gather (not no_fold_static_gather); proposal cat 2 constelim"),
    _r(28, _E, "drop_relu_before_clip", "drop-relu-before-clip", "drop-identity", _T,
       "table args.no_drop_relu_before_clip", "mid-table tuple 10/25"),
    _r(29, _E, "constants_to_initializers", "constants-to-initializers", "constelim", _T,
       "table args.no_constants_to_initializers", "mid-table tuple 11/25"),
    _r(30, _E, "merge_parallel_matmul", "merge-parallel-matmul", "merge-parallel-matmul", _T,
       "table args.no_merge_parallel_matmul", "mid-table tuple 12/25"),
    _r(31, _E, "matmul_add_to_gemm", "matmul-add-gemm", "merge-parallel-matmul", _T, "table args.no_matmul_add_gemm",
       "mid-table tuple 13/25"),
    _r(32, _E, "fold_reshape_zero_copy", "fold-reshape-zero-copy", "collapse-reshapes", _T,
       "table args.no_reshape_zero_copy", "mid-table tuple 14/25"),
    _r(33, _E, "nop_concat_expand_pad", "nop-concat-expand-pad", "broadcast-concat", _T,
       "table args.no_nop_concat_expand_pad", "mid-table tuple 15/25"),
    _r(34, _E, "merge_slices", "merge-slices", "merge-slices", _T, "table args.no_merge_slices",
       "mid-table tuple 16/25"),
    _r(35, _E, "slices_to_split", "slices-to-split", "merge-slices", _T, "table not args.slices_to_split",
       "mid-table tuple 17/25; flag expr is the positive normalized attr negated"),
    _r(36, _E, "fold_pad_into_conv", "fold-pad-into-conv", "fold-conv-mul", _T, "table not args.fold_pad_into_conv",
       "mid-table tuple 18/25; flag expr is the positive normalized attr negated"),
    _r(37, _E, "transpose_to_reshape", "transpose-to-reshape", "collapse-reshapes", _T,
       "table args.no_transpose_to_reshape", "mid-table tuple 19/25; first of two transpose_to_reshape sites (second is late)"),
    _r(38, _E, "collapse_layout_chains", "collapse-layout-chains", "collapse-layout-chains", _T,
       "table args.no_collapse_layout_chains", "mid-table tuple 20/25"),
    _r(39, _E, "collapse_unsqueeze_chains", "collapse-unsqueeze-chains", "broadcast-concat", _T,
       "table args.no_collapse_unsqueeze", "mid-table tuple 21/25"),
    _r(40, _E, "collapse_reshapes", "collapse-reshapes", "collapse-reshapes", _T, "table args.no_collapse_reshapes",
       "mid-table tuple 22/25"),
    _r(41, _E, "collapse_transposes", "collapse-transposes", "collapse-transposes", _T,
       "table args.no_collapse_transposes", "mid-table tuple 23/25"),
    _r(42, _E, "fold_conv_mul", "fold-conv-mul", "fold-conv-mul", _T, "table args.no_fold_conv_mul",
       "mid-table tuple 24/25; first of two fold_conv_mul sites (second is late)"),
    _r(43, _E, "fold_conv_add", "fold-conv-add", "fold-conv-mul", _T, "table args.no_fold_conv_add",
       "mid-table tuple 25/25; first of two fold_conv_add sites (second is late, ternary-gated)"),
    _r(44, _E, "eliminate_dead", "dead nodes removed", None, _H, "always",
       "src L7117; follows the mid-table loop (and the --site-list write); NOTE the L7118 loop that follows runs "
       "cse_layout/cse_generic/eliminate_nops (not rows)"),
    _r(45, _E, "cse_layout", "cse-layout", None, _H, "always",
       "src L7118; second site of cse_layout (first is order 18); called via the (name, fn) tuple loop at "
       "source line 7118 (bare name in tuple, loop-variable call)"),
    _r(46, _E, "cse_generic", "cse-generic", None, _H, "always",
       "src L7118; called via the (name, fn) tuple loop at source line 7118 (bare name in tuple, loop-variable call)"),
    _r(47, _E, "eliminate_nops", "nop-elimination", None, _H, "always",
       "src L7118; called via the (name, fn) tuple loop at source line 7118 (bare name in tuple, loop-variable call)"),
    _r(48, _E, "eliminate_dead", "dead nodes removed after nop-elimination", None, _H, "always",
       "src L7121; after the L7118 cse-layout/cse-generic/nop-elimination loop"),
    # ---------------------------------------------------------------- fold
    _r(49, _F, "shapefold", "shapefold", "shape-algebra", _T, "args.shapefold or args.rangefold",
       "src L7130; proposal cat 3 member fold-shape; sets gr.sf_guard when not rangefold"),
    _r(50, _F, "fold_scalar_mul_into_weight", "fold-scalar-mul", "fold-conv-mul", _T,
       "not args.no_fold_scalar_mul", "src L7136"),
    _r(51, _F, "upsample_to_resize", "upsample-resize", "safety-rewrites", _T, "not args.no_safety_rewrites",
       "src L7139"),
    _r(52, _F, "pow_to_square", "pow-square", "safety-rewrites", _T, "not args.no_safety_rewrites", "src L7140"),
    _r(86, _F, "pow_const_int", "pow-const-int", "safety-rewrites", _T, "not args.no_safety_rewrites",
       "0.1.8 new pass; placed after row 52 (pow_to_square) in execution order; Pow(x, n) with a constant "
       "one-element integer exponent: n=0 -> ones initializer (fully static shape only), n=1 -> dropped "
       "(Identity when the output name must persist), n>=2 -> binary square-and-multiply Mul chain; "
       "negative / non-integer / multi-element exponents left alone"),
    _r(84, _F, "materialize_auto_pad", "materialize-auto-pad", "safety-rewrites", _T, "always",
       "0.1.6 new pass; placed after row 52 (pow_to_square) in execution order; category switch only (no CLI flag)"),
    _r(53, _F, "fold_training_batchnorm", "fold-training-batchnorm", "fold-batchnorm", _T,
       "not args.no_fold_training_batchnorm", "src L7142"),
    _r(54, _F, "fold_constants", "constant-fold", "const-eval", _T, "always",
       "src L7144; originally switchless (* cat 1); first of two fold_constants sites (second is the alternation-loop member)"),
    _r(55, _F, "fold_static_if", "fold-static-if", "const-eval", _T, "always",
       "src L7145; originally switchless (* cat 1)"),
    _r(56, _F, "compose_reshapes", "compose-reshapes", "collapse-reshapes", _T, "always",
       "src L7146; originally switchless (* cat 5); no print line"),
    _r(57, _F, "fold_batchnorm", "fold-batchnorm (after constant folding)", "fold-batchnorm", _T,
       "ternary args.no_fold_batchnorm",
       "src L7149; 0 if args.no_fold_batchnorm else fold_batchnorm(gr); audit shows guards=[] (walker misses ternary)"),
    _r(58, _F, "ALTERNATION_LOOP", "fold-static-gather/constant-fold alternation", None, _H, "always",
       "STRUCTURAL ROW, src L7151-7161: for rnd in range(4): sg=fold_static_gather(gr); print if rnd==0 or sg; "
       "break if not sg; std_more,_=fold_constants(gr); std_folded += std_more; break if not std_more. The next two "
       "rows are the loop MEMBERS and run in this order inside the loop, NOT as plain sequence; the exit conditions "
       "(empty sg / empty std_more) are semantics. fold_constants runs only when sg is non-empty."),
    _r(59, _F, "fold_static_gather", "fold-static-gather (round N after constant folding)", "constelim", _T,
       "always",
       "src L7152; LOOP MEMBER of ALTERNATION_LOOP (up to 4 rounds); unconditional at the call site = the 'true hole' "
       "the proposal closes via cat 2 --no-constelim"),
    _r(60, _F, "fold_constants", "constant-fold", "const-eval", _T, "always",
       "src L7157; LOOP MEMBER of ALTERNATION_LOOP (runs only if the round's fold_static_gather returned non-empty); "
       "second fold_constants site"),
    _r(61, _F, "reshape_dynamic_dim", "reshape-dynamic-dim", None, _T, "args.reshape_dynamic_dim",
       "src L7162; opt-in; NOT in proposal section-2 table -> category UNCLASSIFIED (None)"),
    _r(62, _F, "canonicalize_reshape_spec", "canonicalize-reshape-spec", "fold-shape-reshape", _T,
       "not args.no_canonicalize_reshape_spec", "src L7164"),
    _r(63, _F, "eliminate_identity_reshape_flatten", "identity-reshape-flatten", "collapse-reshapes", _T,
       'not getattr(args, "no_identity_reshape_flatten", False)',
       "src L7166; getattr guard: attribute may be absent from args"),
    _r(64, _F, "drop_output_noops", "drop-output-noops", "drop-identity", _T,
       'not getattr(args, "no_drop_output_noops", False)',
       "src L7168; getattr guard: attribute may be absent from args"),
    _r(65, _F, "arith_identities", "arith-identities", "arith-identities", _T, "not args.no_arith_identities",
       "src L7173"),
    _r(66, _F, "eliminate_dead", "dead nodes removed after constant-fold", None, _H, "always", "src L7175"),
    _r(67, _F, "dedup_fixpoint", "fold dedup fixpoint", "shape-algebra", _T, "args.shapefold or args.rangefold",
       "src L7177; NOT in proposal section-2 table; category assigned by JUDGEMENT to shape-algebra (identical guard "
       "to shapefold) -- confirm or reassign"),
    _r(68, _F, "constelim", "constelim", "constelim", _T, "args.constelim",
       "src L7179; normalized to not args.no_constelim"),
    _r(69, _F, "eliminate_dead", "dead nodes removed after constelim", None, _H, "args.constelim",
       "src L7181; inside the args.constelim block"),
    _r(70, _F, "consteval", "const-eval", "const-eval", _T, "args.const_eval",
       "src L7190; normalized to not args.no_const_eval; source has a redundant nested 'if args.const_eval' "
       "(L7185/7186); side effects outside the call: sets _CEV2_STATE, writes <dst>.cev2_regions.json"),
    _r(71, _F, "eliminate_dead", "dead nodes removed after const-eval", None, _H, "args.const_eval",
       "src L7197; inside the args.const_eval block"),
    # ---------------------------------------------------------------- late
    _r(72, _L, "collapse_conv_affine_chain", "collapse-conv-affine", "fold-batchnorm", _T,
       "not args.no_collapse_conv_affine", "src L7205"),
    _r(73, _L, "fold_conv_mul", "fold-conv-mul (late)", "fold-conv-mul", _T, "not args.no_fold_conv_mul",
       "src L7208; second fold_conv_mul site (first is early mid-table)"),
    _r(74, _L, "fold_affine_through_relu", "fold-affine-through-relu", "fold-batchnorm", _T,
       "not args.no_fold_affine_through_relu", "src L7211"),
    _r(75, _L, "fold_conv_add", "fold-conv-add (late)", "fold-conv-mul", _T, "ternary args.no_fold_conv_add",
       "src L7212; [] if args.no_fold_conv_add else fold_conv_add(gr); audit shows guards=[] (walker misses ternary); "
       "second fold_conv_add site (first is early mid-table)"),
    _r(76, _L, "_subgraph_clean", "subgraph-clean", "cse-before-merge", _T, "not args.no_subgraph_clean",
       "src L7215; called with gr.nodes"),
    _r(77, _L, "drop_identity_split", "drop-identity-split", "drop-identity", _T,
       "not args.no_drop_identity_split", "src L7221"),
    _r(78, _L, "transpose_to_reshape", "transpose-to-reshape (late)", "collapse-reshapes", _T,
       "not args.no_transpose_to_reshape", "src L7225; second transpose_to_reshape site (first is early mid-table)"),
    _r(79, _L, "unique_node_names", "unique-node-names", "cse-before-merge", _T, "not args.no_unique_node_names",
       "src L7227; called with gr.nodes"),
    _r(80, _L, "initdedup", "dedup-initializers", "cse-before-merge", _T, "not args.no_dedup_initializers",
       "src L7233; called as initdedup(gr, _dst, skip_dead=True)"),
    _r(81, _L, "finalize", "finalize", None, _H, "always", "src L7235"),
    _r(82, _L, "_const_residue", "const-residue", None, _H, "always", "src L7238; diagnostic only, called with gr.g"),
    _r(83, _L, "_identity_pass", "identity", None, _H, "always", "src L7241; diagnostic print only"),
]

# ---------------------------------------------------------------------------
# Summary
#   rows: 84  (early 48, fold 24, late 12)
#     = 58 call sites (54 audit + 3 tuple-loop at L7118 + row 86 added in 0.1.8) + 25 mid-table tuples
#       + 1 ALTERNATION_LOOP structural row
#   distinct fn: 74 including the ALTERNATION_LOOP structural row (73 real)
# Call sites whose category could not be classified (category None, kind transform):
#   qdq_convs (args.qdq_fpn), qdq_tensor (args.qdq_value), reshape_dynamic_dim (args.reshape_dynamic_dim)
#   -- opt-in passes absent from the proposal section-2 table. All guards themselves were classified.
# Category assigned by judgement (absent from proposal table): dedup_fixpoint -> shape-algebra.
# Deviations / things to know:
#   * ORDER: the brief says the 25 mid-table tuples sit at the END of early, after the audit's two early
#     eliminate_dead rows. In the source (L7085-7117) the table runs BEFORE both eliminate_dead calls
#     (with the L7118 loop between them), so rows follow SOURCE execution order.
#   * AMENDED (subtask 1B): the L7118 tuple-loop calls cse_layout (2nd site), cse_generic and eliminate_nops
#     now have rows 45-47 (the earlier not-rows claim came from an AST-audit blind spot). A registry-driven
#     dispatcher must run them as the loop at L7118 between the two early eliminate_dead rows.
#   * Ternary guards (fold_batchnorm x2, fold_conv_add late) verified against source.
#   * Table-row guards are the tuple's SKIP flag verbatim; the pass runs when it is falsy.
# ---------------------------------------------------------------------------
