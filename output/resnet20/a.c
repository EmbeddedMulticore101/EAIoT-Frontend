#include <stdio.h>
#include <stdlib.h>
#include "resnet20_pruned_quant.c" 

int main() {
    float input[1][3][32][32]; 
    float output[1][10];

    FILE *f = fopen("cifer10_input.bin", "rb");

    fread(input, sizeof(float), 3 * 32 * 32, f);
    fclose(f);

    entry(input, output);
    printf("--- UnQuantized Model Output ---");
    for(int i = 0; i < 10; i++) {
        printf("Class %d: %f\n", i, output[0][i]);
    }

    return 0;
}