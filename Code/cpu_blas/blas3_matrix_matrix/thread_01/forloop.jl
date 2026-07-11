using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra

# Get user input
print("Enter the number of rows of matrix A (m): ")
m = parse(Int, readline())

print("Enter the number of columns of matrix A / rows of matrix B (k): ")
k = parse(Int, readline())

print("Enter the number of columns of matrix B (n): ")
n = parse(Int, readline())

flops = 2.0 * m * n * k
times_forloop = Float64[]

function matmat_forloop(A, B)
    C = zeros(Float64, size(A,1), size(B,2))
    @inbounds for i in 1:size(A,1)
        for j in 1:size(B,2)
            s = 0.0
            for p in 1:size(A,2)
                s += A[i,p] * B[p,j]
            end
            C[i,j] = s
        end
    end
    return C
end

println("\nRun | For-loop Time (s)")
println("----------------------")

last_A = nothing
last_B = nothing
last_C_forloop = nothing

for i in 1:10
    A = rand(1.0:0.01:10.0, m, k)
    B = rand(1.0:0.01:10.0, k, n)

    bench_for = @benchmark matmat_forloop($A, $B)
    time_for = minimum(bench_for.times) / 1e9
    push!(times_forloop, time_for)

    @printf("%3d | %16.15f\n", i, time_for)

    global last_A = A
    global last_B = B
    global last_C_forloop = matmat_forloop(A, B)
end

avg_time_forloop = mean(times_forloop)
gflops_forloop = (flops / avg_time_forloop) / 1e9

# Compute built-in multiplication once for comparison
y_builtin = last_A * last_B

println("\nAverage For-loop Time: ", @sprintf("%.15f seconds", avg_time_forloop))
println("Average For-loop GFLOPS: ", @sprintf("%.3f", gflops_forloop))
println("Are manual for-loop and built-in results approximately equal? ", isapprox(last_C_forloop, y_builtin))
println("Number of Threads: ", Base.Threads.nthreads())  # corrected line
