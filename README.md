# 🧮 Parallel Matrix Convolution

<div align="center">

![C++](https://img.shields.io/badge/C%2B%2B-00599C?style=for-the-badge&logo=c%2B%2B&logoColor=white)
![OpenMP](https://img.shields.io/badge/OpenMP-4285F4?style=for-the-badge&logo=openmp&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)

![Convolution Example](source/Convolution-Example.gif)

_High-performance parallel matrix convolution using OpenMP_

</div>

## 📖 Overview

This project implements a **parallel matrix convolution algorithm** using C++ and OpenMP. The program efficiently computes 2D convolution operations by distributing the workload across multiple threads, significantly improving performance for large matrices.

### ✨ Key Features

- 🚀 **Parallel Processing**: Utilizes OpenMP for multi-threaded execution
- 🔧 **Configurable Parameters**: Customizable matrix size, filter size, and thread count
- 📊 **Performance Monitoring**: Built-in timing and performance analysis
- 💾 **File I/O Operations**: Automatic saving of input matrices and results
- 🎯 **Quadrant-based Division**: Intelligent workload distribution across threads

## 🛠️ Technologies Used

| Technology             | Purpose                        |
| ---------------------- | ------------------------------ |
| **C++**                | Core programming language      |
| **OpenMP**             | Parallel programming framework |
| **Visual Studio Code** | Development environment        |

## 🚀 Quick Start

### Prerequisites

- GCC compiler with OpenMP support
- C++11 or later

### Compilation

```bash
g++ final_file.cpp -o final_file -fopenmp
```

### Execution

#### Command Line Version

```bash
./final_file <matrix_size> <filter_size> <thread_count>

# Example: 1000x1000 matrix with 50x50 filter using 8 threads
./final_file 1000 50 8
```

#### Interactive Version

```bash
g++ main.cpp -o main -fopenmp
./main
```

## 📁 Project Structure

```
PDC Project/
├── source/
│   ├── final_file.cpp      # Command-line version with optimized parallelization
│   ├── main.cpp            # Interactive version with user input
│   ├── *.txt               # Generated matrix files and thread outputs
│   └── *.exe               # Compiled executables
├── documentation/
│   ├── output.jpg          # Program execution screenshot
│   ├── *.pdf               # Project reports and presentations
│   └── *.docx              # Documentation files
└── README.md
```

## 🔧 Algorithm Details

The convolution algorithm divides the output matrix into **four quadrants** and assigns thread pairs to each:

- **Threads 0 & 1**: First quadrant (top-left)
- **Threads 2 & 3**: Second quadrant (top-right)
- **Threads 4 & 5**: Third quadrant (bottom-left)
- **Threads 6 & 7**: Fourth quadrant (bottom-right)

Each thread computes convolution using the formula:

```
output[i][j] = Σ(filter[p][q] * input[i+p][j+q]) / filter_size²
```

## 📊 Performance

The program automatically measures and reports:

- **Execution time** for parallel convolution
- **Matrix dimensions** and filter size
- **Thread utilization** and workload distribution

## 📸 Demo

![Program Execution](source/output.jpg)

_Example output showing parallel convolution execution with performance metrics_

## 🏗️ Build Instructions

### Windows (Visual Studio Code)

```cmd
g++ -fopenmp final_file.cpp -o final_file.exe
final_file.exe 1000 50 8
```

### Linux/macOS

```bash
g++ -fopenmp final_file.cpp -o final_file
./final_file 1000 50 8
```

## 📝 Input/Output Files

| File                    | Description                       |
| ----------------------- | --------------------------------- |
| `Original_matrix.txt`   | Source matrix data                |
| `filter_matrix.txt`     | Convolution filter coefficients   |
| `ConvolutionMatrix.txt` | Final convolution result          |
| `thread[X]and[Y].txt`   | Partial results from thread pairs |

## 🎯 Use Cases

- **Image Processing**: Applying filters for edge detection, blurring, sharpening
- **Signal Processing**: Audio and digital signal filtering
- **Computer Vision**: Feature extraction and pattern recognition
- **Scientific Computing**: Mathematical analysis and simulations

## 🔬 Technical Specifications

- **Parallel Framework**: OpenMP with dynamic scheduling
- **Memory Management**: Dynamic allocation for large matrices
- **Thread Safety**: Shared memory access with proper synchronization
- **Performance Optimization**: Quadrant-based load balancing

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -m 'Add new feature'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- **Source Code** - _Sabih Qureshi_
- **Documentation** - _Mehreen Khan_

---

<div align="center">

**⭐ Star this repository if you found it helpful!**

_Built with ❤️ for parallel computing enthusiasts_

</div>
