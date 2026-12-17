// Host only. Included after the last device function in the generated responder.
// Only the listener writes. Python copies after join. Never read procfs at a gate.
#include <sys/resource.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>

struct TailPoint {
  long long t, cpu, sys, invol, vol, faults, core;
};
static inline TailPoint tail_snapshot(u64 now) {
  timespec c;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c);
  struct rusage ru;
  getrusage(RUSAGE_THREAD, &ru);
  return {(long long)now, c.tv_sec * 1000000000LL + c.tv_nsec,
          ru.ru_stime.tv_sec * 1000000000LL + ru.ru_stime.tv_usec * 1000LL,
          ru.ru_nivcsw, ru.ru_nvcsw, ru.ru_minflt, sched_getcpu()};
}
static constexpr size_t tail_limit = 150000;
struct TailData {
  bool enabled = false;
  size_t n = 0;
  long long cid = -1;
  long long rows[tail_limit][10];
  TailPoint last{};
  void add(int phase, long long value, const TailPoint& p) {
    if (n < tail_limit) {
      auto a = rows[n];
      a[0] = cid; a[1] = phase; a[2] = value;
      a[3] = p.t; a[4] = p.cpu; a[5] = p.sys; a[6] = p.invol;
      a[7] = p.vol; a[8] = p.faults; a[9] = p.core;
    }
    ++n;
  }
  void mark(int phase, long long value=0) {
    if (enabled) add(phase, value, tail_snapshot(rsp_now()));
  }
  void poll() {
    // One vDSO clock per recv attempt. Extra counters at most every 50 us.
    const u64 now = rsp_now();
    if (now - last.t < 50000) return;
    TailPoint p = tail_snapshot(now);
    if (now - last.t >= 250000) {
      add(1, 0, last);
      add(2, 0, p);
    }
    last = p;
  }
};
static TailData tail;

std::vector<int64_t> rsp_tail_rows() {
  TORCH_CHECK(tail.n <= tail_limit, "listener trace buffer full");
  std::vector<int64_t> out;
  out.reserve(10*tail.n);
  for (size_t i = 0; i < tail.n; ++i)
    for (long long v : tail.rows[i]) out.push_back(v);
  return out;
}
