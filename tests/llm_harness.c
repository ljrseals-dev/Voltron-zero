/* Linux harness: links the *same* src/llm.asm used by the kernel.
 *   llm_harness logits "prompt"      -> 256 logits after the prompt
 *   llm_harness greedy "prompt" N    -> hex of N greedy bytes
 *   llm_harness sample "prompt" N T SEED -> sampled text
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
extern const float *llm_forward(int token, int pos);
extern long llm_generate(const uint8_t *p, long len, long max_new, float temp, void (*emit)(int), uint64_t seed);
static int hex;
static void emit(int b) { if (hex) printf("%02x", b); else putchar(b); }
int main(int argc, char **argv) {
    const char *mode = argv[1], *prompt = argv[2];
    if (!strcmp(mode, "logits")) {
        const float *l = 0;
        for (size_t i = 0; i < strlen(prompt); i++) l = llm_forward((uint8_t)prompt[i], (int)i);
        for (int i = 0; i < 256; i++) printf("%.6f\n", l[i]);
    } else if (!strcmp(mode, "greedy")) {
        hex = 1; llm_generate((const uint8_t *)prompt, strlen(prompt), atol(argv[3]), 0.0f, emit, 1); puts("");
    } else {
        hex = 0; fputs(prompt, stdout);
        llm_generate((const uint8_t *)prompt, strlen(prompt), atol(argv[3]), (float)atof(argv[4]), emit, strtoull(argv[5], 0, 10)); puts("");
    }
    return 0;
}
