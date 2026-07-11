using CUDA
using Printf
using Statistics

function gflops(n, time_s)
    return (2 * n^3) / (time_s * 1e9)
end

function main()
    if length(ARGS) < 1
        println("Usage: julia script.jl <matrix_size>")
        exit(1)
    end

    n = parse(Int, ARGS[1])
    println("Matrix size: $n x $n")

    # Allocate matrices on GPU
    A = CUDA.rand(Float32, n, n)
    B = CUDA.rand(Float32, n, n)
    C = CUDA.zeros(Float32, n, n)

    # Warmup
    CUDA.CUBLAS.gemm!('N', 'N', 1.0f0, A, B, 0.0f0, C)
    synchronize()

    times_s = Float64[]

    println("\nRunning 10 benchmark runs:")

    for i in 1:10
        start = time_ns()
        CUDA.CUBLAS.gemm!('N', 'N', 1.0f0, A, B, 0.0f0, C)
        synchronize()
        stop = time_ns()
        elapsed_s = (stop - start) / 1e9
        push!(times_s, elapsed_s)
        @printf("Run %2d: %15.10f s\n", i, elapsed_s)
    end

    avg_time_s = mean(times_s)
    avg_gflops = gflops(n, avg_time_s)

    println("\nSummary:")
    println("Average Time (s): ", @sprintf("%.10f", avg_time_s))
    println("Average GFLOPS  : ", round(avg_gflops, digits=3))
end

main()

