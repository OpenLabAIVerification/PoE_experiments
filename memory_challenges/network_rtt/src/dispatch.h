#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// One responder thread owns init/run/close. After successful init a witness
// thread may call ref independently until the owner closes the probe.
// mode: launch, copy, graph, persist. index counts 32-byte blocks.
int probe_init(const char *mode, uint64_t bytes, uint64_t seed);
int probe_run(uint64_t index, uint8_t *result32);
int probe_ref(uint64_t index, uint8_t *expected32);
int probe_close(void);

#ifdef __cplusplus
}
#endif
