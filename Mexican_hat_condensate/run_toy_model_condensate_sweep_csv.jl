include(joinpath(@__DIR__, "toy_model_condensate.jl"))

function print_usage_and_exit()
    println(
        """
        Usage:
          julia run_toy_model_condensate_sweep_csv.jl [--Eg VAL] [--k0 VAL] [--epsilon_prime VAL] [--dtimesk0 VAL] [--temp VAL]

        Notes:
          - d is computed as d = dtimesk0 / k0
          - k0 must be nonzero
          - temp must be positive
        """,
    )
    exit(0)
end

function parse_cli_params(args::Vector{String})
    params = Dict{String, Float64}(
        "Eg" => 0.1,
        "k0" => 1.0,
        "epsilon_prime" => 1.0,
        "dtimesk0" => 1000.0,
        "temp" => 0.1,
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

        if !haskey(params, key)
            error("Unknown argument --$key. Use --help for valid options.")
        end

        params[key] = parse(Float64, val_str)
        i += 1
    end

    return params
end

# Match notebook sweep style by scanning (b, V0).
b_values = range(0, 6.5, 40)
V0_values = range(0.01, 20, 30)

params = parse_cli_params(ARGS)
Eg = params["Eg"]
k0 = params["k0"]
epsilon_prime = params["epsilon_prime"]
dtimesk0 = params["dtimesk0"]
temp = params["temp"]

if iszero(k0)
    error("k0 must be nonzero.")
end
if temp <= 0
    error("temp must be positive.")
end

d = dtimesk0 / k0

token(x) = replace(replace(string(x), "." => "p"), "-" => "m")
output_csv = joinpath(
    @__DIR__,
    "toy_model_condensate_sweep_dtk$(token(dtimesk0))_Eg$(token(Eg))_T$(token(temp)).csv",
)

println("Running condensate sweep with parameters:")
println("  Eg = $Eg")
println("  k0 = $k0")
println("  epsilon_prime = $epsilon_prime")
println("  dtimesk0 = $dtimesk0")
println("  d = $d")
println("  temp = $temp")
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

    total = length(b_values) * length(V0_values)
    idx = 0

    for b in b_values
        for V0 in V0_values
            idx += 1
            println("[$idx/$total] b=$b, V0=$V0")

            result = compute_toy_model_condensate_channel_eigenvalues(
                Float64(b),
                Eg,
                Float64(V0),
                temp,
                k0,
                d,
                epsilon_prime,
            )

            eigenvalues_for_csv =
                result.best_eigenvalue < 1 ? fill(NaN, length(result.eigenvalues)) : result.eigenvalues

            row = vcat(
                string(b),
                string(V0),
                string(temp),
                string(dtimesk0),
                string(Eg),
                string(k0),
                string(d),
                string(epsilon_prime),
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
