include(joinpath(@__DIR__, "toy_model_condensate.jl"))

function print_usage_and_exit()
    println(
        """
        Usage:
          julia run_toy_model_condensate_sweep_bT_csv.jl [--Eg VAL] [--k0 VAL] [--epsilon_prime VAL] [--dtimesk0 VAL] [--V0 VAL] [--bmin VAL] [--bmax VAL] [--nb INT] [--Tmin VAL] [--Tmax VAL] [--nT INT]

        Defaults:
          - V0 = 10
          - b in [1, 6.5] with nb = 40 points
          - T in [0.01, 1] with nT = 30 points

        Notes:
          - d is computed as d = dtimesk0 / k0
          - k0 must be nonzero
          - all temperatures must be positive
        """,
    )
    exit(0)
end

function parse_cli_params(args::Vector{String})
    float_params = Dict{String, Float64}(
        "Eg" => 0.1,
        "k0" => 1.0,
        "epsilon_prime" => 1.0,
        "dtimesk0" => 1000.0,
        "V0" => 10.0,
        "bmin" => 0.0,
        "bmax" => 6.5,
        "Tmin" => 0.01,
        "Tmax" => 0.5,
    )

    int_params = Dict{String, Int}(
        "nb" => 20,
        "nT" => 16,
    )

    i = 1
    while i <= length(args)
        arg = args[i]

        if arg in ("--help", "-h")
            print_usage_and_exit()
        end

        if !startswith(arg, "--")
            error("Unrecognized argument format: $arg. Use --key value or --key=value.")
        end

        key = ""
        val_str = ""
        if occursin("=", arg)
            kv = split(arg[3:end], "=", limit = 2)
            key = kv[1]
            val_str = kv[2]
        else
            key = arg[3:end]
            i += 1
            i > length(args) && error("Missing value for argument --$key")
            val_str = args[i]
        end

        if haskey(float_params, key)
            float_params[key] = parse(Float64, val_str)
        elseif haskey(int_params, key)
            int_params[key] = parse(Int, val_str)
        else
            error("Unknown argument --$key. Use --help for valid options.")
        end

        i += 1
    end

    return (
        Eg = float_params["Eg"],
        k0 = float_params["k0"],
        epsilon_prime = float_params["epsilon_prime"],
        dtimesk0 = float_params["dtimesk0"],
        V0 = float_params["V0"],
        bmin = float_params["bmin"],
        bmax = float_params["bmax"],
        Tmin = float_params["Tmin"],
        Tmax = float_params["Tmax"],
        nb = int_params["nb"],
        nT = int_params["nT"],
    )
end

params = parse_cli_params(ARGS)

if iszero(params.k0)
    error("k0 must be nonzero.")
end
if params.nb < 1
    error("nb must be at least 1.")
end
if params.nT < 1
    error("nT must be at least 1.")
end
if params.Tmin <= 0 || params.Tmax <= 0
    error("Tmin and Tmax must be positive.")
end
if params.bmin > params.bmax
    error("bmin must be <= bmax.")
end
if params.Tmin > params.Tmax
    error("Tmin must be <= Tmax.")
end

d = params.dtimesk0 / params.k0
b_values = range(params.bmin, params.bmax, length = params.nb)
temp_values = range(params.Tmin, params.Tmax, length = params.nT)

token(x) = replace(replace(string(x), "." => "p"), "-" => "m")
output_dir = joinpath(@__DIR__, "phase_diagram_with_temp")
mkpath(output_dir)
output_csv = joinpath(
    output_dir,
    "toy_model_condensate_sweep_fixedV$(token(params.V0))_b$(token(params.bmin))to$(token(params.bmax))_T$(token(params.Tmin))to$(token(params.Tmax))_nb$(params.nb)_nT$(params.nT).csv",
)

println("Running condensate sweep with parameters:")
println("  Eg = $(params.Eg)")
println("  k0 = $(params.k0)")
println("  epsilon_prime = $(params.epsilon_prime)")
println("  dtimesk0 = $(params.dtimesk0)")
println("  d = $d")
println("  V0 = $(params.V0)")
println("  b range = [$(params.bmin), $(params.bmax)] with $(params.nb) points")
println("  T range = [$(params.Tmin), $(params.Tmax)] with $(params.nT) points")
println("  output_dir = $output_dir")
println("  output_csv = $output_csv")

header = [
    "b",
    "V0",
    "temp",
    "dtimesk0",
    "Eg",
    "k0",
    "d",
    "epsilon_prime",
    "lambda_l_-5",
    "lambda_l_-4",
    "lambda_l_-3",
    "lambda_l_-2",
    "lambda_l_-1",
    "lambda_l_0",
    "lambda_l_1",
    "lambda_l_2",
    "lambda_l_3",
    "lambda_l_4",
    "lambda_l_5",
    "best_l",
    "best_lambda",
]

open(output_csv, "w") do io
    println(io, join(header, ","))
    flush(io)

    total = length(b_values) * length(temp_values)
    idx = 0

    for temp in temp_values
        for b in b_values
            idx += 1
            println("[$idx/$total] b=$b, temp=$temp")

            result = compute_toy_model_condensate_channel_eigenvalues(
                Float64(b),
                params.Eg,
                params.V0,
                Float64(temp),
                params.k0,
                d,
                params.epsilon_prime,
            )

            eigenvalues_for_csv =
                result.best_eigenvalue < 1 ? fill(NaN, length(result.eigenvalues)) : result.eigenvalues

            row = vcat(
                string(b),
                string(params.V0),
                string(temp),
                string(params.dtimesk0),
                string(params.Eg),
                string(params.k0),
                string(d),
                string(params.epsilon_prime),
                string.(eigenvalues_for_csv),
                string(result.best_l),
                string(result.best_eigenvalue),
            )
            println(io, join(row, ","))
            flush(io)
        end
    end
end

println("Saved: $output_csv")
