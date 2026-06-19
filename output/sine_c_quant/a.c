#include <stdio.h>
#include <stdlib.h>
#include "lstm_quant.c" 
int main() {
    float input[1][10][1];
    float output[1][1];

    FILE *f = fopen("sine_input.bin", "rb");


    size_t read_count = fread(input, sizeof(float), 10, f);
    fclose(f);


    entry(input, output);

    printf("Predicted sine value: %f\n", output[0][0]);

    return 0;
}