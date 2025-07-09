#include <stdlib.h>
#include <omp.h>
#include <time.h>
#include <bits/stdc++.h>

using namespace std;

int main() {
    // Welcome message
    cout << "============ Parallel Matrix Convolution Program ============\n";
    cout << "Welcome! This program performs matrix convolution using parallel processing.\n\n";

    // Prompt user for input instead of relying on command-line arguments
    int size_of_matrix, filter_size, thread_count;

    cout << "Please enter the size of the matrix (NxN): ";
    cin >> size_of_matrix;

    cout << "Please enter the size of the filter (MxM): ";
    cin >> filter_size;

    // Ensure filter size is less than or equal to the matrix size
    if (filter_size > size_of_matrix) {
        cout << "Error: Filter size must be less than or equal to the matrix size." << endl;
        return -1;
    }

    cout << "Please enter the number of threads to use: ";
    cin >> thread_count;

    // Calculate the size of the convolution matrix
    int convolution_matrix_size = size_of_matrix - filter_size + 1;
    int middle_filter = convolution_matrix_size / 2;

    // Allocating memory for the original matrix and convolution matrix
    int **matrix_o = (int **)malloc(size_of_matrix * sizeof(int *));
    int **convolution_matrix = (int **)malloc(convolution_matrix_size * sizeof(int *));
    int **filter = (int **)malloc(filter_size * sizeof(int *));

    for (int i = 0; i < convolution_matrix_size; i++) {
        convolution_matrix[i] = (int *)malloc(convolution_matrix_size * sizeof(int));
    }

    // Random matrix generation or user input
    char random_choice;
    cout << "Do you want to generate random values for the matrix? (y/n): ";
    cin >> random_choice;

    if (random_choice == 'y' || random_choice == 'Y') {
        srand(time(NULL));
    }

    // Assigning values to the original matrix
    ofstream matrix;
    matrix.open("Original_matrix.txt");

    cout << "\nGenerating matrix...\n";
    for (int i = 0; i < size_of_matrix; i++) {
        matrix_o[i] = (int *)malloc(size_of_matrix * sizeof(int));
        for (int j = 0; j < size_of_matrix; j++) {
            if (random_choice == 'y' || random_choice == 'Y') {
                matrix_o[i][j] = rand() % 256;  // Randomly generate matrix elements
            } else {
                cout << "Enter value for matrix[" << i << "][" << j << "]: ";
                cin >> matrix_o[i][j];
            }
            matrix << matrix_o[i][j] << " ";  // Write to file
        }
        matrix << endl;
    }
    matrix.close();

    // Filter matrix generation or user input
    char filter_choice;
    cout << "\nDo you want to generate a random filter matrix? (y/n): ";
    cin >> filter_choice;

    ofstream filter_matrix;
    filter_matrix.open("filter_matrix.txt");

    cout << "\nGenerating filter matrix...\n";
    for (int i = 0; i < filter_size; i++) {
        filter[i] = (int *)malloc(filter_size * sizeof(int));
        for (int j = 0; j < filter_size; j++) {
            if (filter_choice == 'y' || filter_choice == 'Y') {
                filter[i][j] = rand() % 10;  // Random values for filter
            } else {
                cout << "Enter value for filter[" << i << "][" << j << "]: ";
                cin >> filter[i][j];
            }
            filter_matrix << filter[i][j] << " ";  // Write to file
        }
        filter_matrix << endl;
    }
    filter_matrix.close();

    // Perform convolution in parallel
    cout << "\nPerforming convolution with " << thread_count << " threads...\n";
    double start_time = omp_get_wtime(); // Timer start

    #pragma omp parallel num_threads(thread_count) shared(matrix_o, filter, convolution_matrix)
    {
        int i, j, p, q, sum, count;
        int thread_num = omp_get_thread_num();

        // Assign thread to specific quadrants
        if (thread_num == 0 || thread_num == 1) {
            cout << "Thread " << thread_num << " is working on the 1st quadrant...\n";
            #pragma omp for schedule(dynamic)
            for (i = 0; i < middle_filter; i++) {
                for (j = 0; j < middle_filter; j++) {
                    sum = 0;
                    count = 0;
                    for (p = 0; p < filter_size; p++) {
                        for (q = 0; q < filter_size; q++) {
                            sum += filter[p][q] * matrix_o[i + p][j + q];
                            count++;
                        }
                    }
                    convolution_matrix[i][j] = sum / count;
                }
            }
        } else if (thread_num == 2 || thread_num == 3) {
            cout << "Thread " << thread_num << " is working on the 2nd quadrant...\n";
            #pragma omp for schedule(dynamic)
            for (i = 0; i < middle_filter; i++) {
                for (j = middle_filter; j < convolution_matrix_size; j++) {
                    sum = 0;
                    count = 0;
                    for (p = 0; p < filter_size; p++) {
                        for (q = 0; q < filter_size; q++) {
                            sum += filter[p][q] * matrix_o[i + p][j + q];
                            count++;
                        }
                    }
                    convolution_matrix[i][j] = sum / count;
                }
            }
        }
    }

    double total_time = omp_get_wtime() - start_time;

    // Output results and timing
    cout << "\n============================================================\n";
    cout << "Convolution complete! Time taken: " << fixed << setprecision(4) << total_time << " seconds\n";
    cout << "Matrix size: " << size_of_matrix << "x" << size_of_matrix << "\n";
    cout << "Convolution Matrix size: " << convolution_matrix_size << "x" << convolution_matrix_size << "\n";
    cout << "============================================================\n";

    // Save convolution matrix to file
    ofstream mat_d;
    mat_d.open("ConvolutionMatrix.txt");
    for (int i = 0; i < convolution_matrix_size; i++) {
        for (int j = 0; j < convolution_matrix_size; j++) {
            mat_d << convolution_matrix[i][j] << " ";
        }
        mat_d << endl;
    }
    mat_d.close();

    // Free allocated memory
    for (int i = 0; i < size_of_matrix; i++) {
        free(matrix_o[i]);
        if (i < convolution_matrix_size) free(convolution_matrix[i]);
    }
    free(matrix_o);
    free(convolution_matrix);
    for (int i = 0; i < filter_size; i++) {
        free(filter[i]);
    }
    free(filter);

    return 0;
}
