using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra.BLAS  # Explicit BLAS import

print("Enter the size of the vectors: ")
n = parse(Int, readline())

flops = 2.0 * n
times = Float64[]

println("\nRun | Time (s)")
println("--------------")

for i in 1:10
    x = rand(1.0:0.01:10.0, n)
    y = rand(1.0:0.01:10.0, n)

    bench = @benchmark BLAS.dot($x, $y)
    time_sec = minimum(bench.times) / 1e9  # ns to s

    push!(times, time_sec)
    @printf("%3d | %24.15f\n", i, time_sec)
end

avg_time = mean(times)
gflops = (flops / avg_time) / 1e9

println("\nAverage Time: ", @sprintf("%.15f seconds", avg_time))
println("Average GFLOPS: ", @sprintf("%.3f", gflops))



