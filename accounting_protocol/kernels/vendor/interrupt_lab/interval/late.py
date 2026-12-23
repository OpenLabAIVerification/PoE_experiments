"""One tile of lookahead, unchanged commit boundaries.

The TMA issuer of tile i+1 decides on the next grant while that tile
still has all 40 K stages to load. Move the decision under the existing
lane election. Both blocks still need the same token before they start
tile i+2. This avoids a separate divergent branch for lane zero in the
producer warp and allows a later flag read on every interval.
"""
from fixed_ext import change, tile_ext


def specialize(files,period):
    pp = files["pause_pingpong.hpp"]
    start = pp.index("          if ((pause_it & mask) == 0 && block_rank_in_cluster")
    end = pp.index("          ++pause_it;",start)
    pp = change(pp,pp[start:end],"")
    # pause_it already counts the current tile at the point of the call.
    files["pause_pingpong.hpp"] = change(pp, """            block_rank_in_cluster,
            shared_storage.tensors.mainloop
          );
          // Update starting pipeline state for the next tile""", """            block_rank_in_cluster,
            shared_storage.tensors.mainloop, pause_it, params.pause, pause_s
          );
          // Update starting pipeline state for the next tile""")
    key = tile_ext.COLLECTIVE
    header = change(files[key], """      TensorStorage& shared_tensors) {
    int lane_predicate = cute::elect_one_sync();""", """      TensorStorage& shared_tensors,
      int boundary, fixed_lab_mma3::PauseArgs const& pause, int* pause_s) {
    int lane_predicate = cute::elect_one_sync();""")
    branch = """    if (lane_predicate) {
      Tensor sA = make_tensor"""
    header = change(header,branch,"""    if (lane_predicate) {
      if (((boundary - 2) & (PERIOD - 1)) == 0 && block_rank_in_cluster == 0) {
        bool stop = *reinterpret_cast<int const volatile*>(pause.relay) != 0 ||
                    (pause.force_after >= 0 && boundary >= pause.force_after);
        int token = stop ? ~boundary : boundary + PERIOD;
        fixed_step_mma3::publish(pause_s, 1, token);
        fixed_step_mma3::publish(pause_s, 0, token);
      }
      Tensor sA = make_tensor""".replace("PERIOD",str(period)))
    files[key] = header

    # These are first passes only. The wrapper requires a progress buffer,
    # always sets its last control word as the relay, and always sets mode 1.
    latch = change(files["pause_latch.cuh"], "  s[0] = start_iter - 1;\n  s[1] = kDone;\n", "")
    latch = change(latch, "if (cta == 0 && p.relay != nullptr && p.mode != 0)", "if (cta == 0)")
    files["pause_latch.cuh"] = change(latch,
            "if ((p.mode != 1 && p.mode != 2) || p.relay == nullptr || cta != 0 || lane != 0)",
            "if (cta != 0 || lane != 0)")
    return files
