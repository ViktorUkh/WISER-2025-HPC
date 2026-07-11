using CUDA
using Printf
using Statistics

function gpu_tile_kernel(C, A, B, N, tile_size)
    row = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    col = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if row <= N && col <= N
        acc = 0.0f0
        for kk = 1:tile_size:N
            k_max = min(kk + tile_size - 1, N)
            for k = kk:k_max
                acc += A[row, k] * B[k, col]
            end
        end
        C[row, col] = acc
    end
    return
end

function gflops(n, time_s)
    return (2 * n^3) / (time_s * 1e9)
end

function main()
    if length(ARGS) < 2
        println("Usage: julia script.jl <matrix_size> <tile_size>")
        exit(1)
    end

    n = parse(Int, ARGS[1])
    tile_size = parse(Int, ARGS[2])

    println("Matrix size: $n x $n")
    println("Tile size: $tile_size")

    # Allocate data and copy to GPU
    A = rand(Float32, n, n)
    B = rand(Float32, n, n)
    dA = CuArray(A)
    dB = CuArray(B)
    dC = CuArray(zeros(Float32, n, n))

    threads = (16, 16)
    blocks = (cld(n, threads[1]), cld(n, threads[2]))

    # Warmup
    @cuda threads=threads blocks=blocks gpu_tile_kernel(dC, dA, dB, n, tile_size)
    synchronize()

    times_s = Float64[]

    println("\nRunning 10 benchmark runs:")

    for i in 1:10
        start = time_ns()
        @cuda threads=threads blocks=blocks gpu_tile_kernel(dC, dA, dB, n, tile_size)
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

