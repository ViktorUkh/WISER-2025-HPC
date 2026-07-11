using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra

function main()
    if length(ARGS) < 3
        println("Usage: julia script.jl <size> <julia_threads> <blas_threads>")
        println("Example: julia script.jl 1000000 4 4")
        return
    end

    n = parse(Int, ARGS[1])
    julia_threads = parse(Int, ARGS[2])
    blas_threads = parse(Int, ARGS[3])

    # Set BLAS threads
    BLAS.set_num_threads(blas_threads)
    println("BLAS threads set to: ", BLAS.get_num_threads())

    # Inform about Julia threads environment variable (cannot be changed at runtime)
    println("Please set JULIA_NUM_THREADS environment variable to $julia_threads before running this script.")
    println("Current JULIA_NUM_THREADS: ", Threads.nthreads())

    flops = 2.0 * n
    times = Float64[]

    println("\nRun | Time (s)")
    println("--------------")

    function dot_builtin(x, y)
        return sum(x .* y)
    end

    for i in 1:10
        x = rand(1.0:0.01:10.0, n)
        y = rand(1.0:0.01:10.0, n)

        bench = @benchmark dot_builtin($x, $y)
        time_sec = minimum(bench.times) / 1e9  # ns to s

        push!(times, time_sec)
        @printf("%3d | %24.15f\n", i, time_sec)
    end

    avg_time = mean(times)
    gflops = (flops / avg_time) / 1e9

    println("\nAverage Time: ", @sprintf("%.15f seconds", avg_time))
    println("Average GFLOPS: ", @sprintf("%.3f", gflops))
end

main()



