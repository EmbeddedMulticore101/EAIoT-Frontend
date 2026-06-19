#include <stdio.h>
#include <stdlib.h>
#include "mnist_cnn_pruned.c" 

int main() {
    float input[1][1][28][28]; 
    float output[1][10];

    FILE *f = fopen("mnist_input.bin", "rb");

    fread(input, sizeof(float), 1 * 1 * 28 * 28, f);
    fclose(f);

    entry(input, output);
    printf("--- UnQuantized Model Output ---");
    for(int i = 0; i < 10; i++) {
        printf("Class %d: %f\n", i, output[0][i]);
    }

    return 0;
}