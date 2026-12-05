using LinearAlgebra

"""
    compute_toy_model_channel_energies(b, Eg, V0, k0, d, epsilon_prime;
        nn=101, nTheta_bulk=120, nTheta_diag=600, diag_k_band_factor=3.0,
        l_values=-5:5, q_epsilon=nothing)

Compute the lowest eigen-energy in each angular-momentum channel `l` for the
toy-model momentum-space Schrödinger problem.

Returns a named tuple:
`(l_values = Vector{Int}, energies = Vector{Float64})`.

Required positional arguments match your notebook parameters:
- `b`
- `Eg`
- `V0`
- `k0`
- `d`
- `epsilon_prime`
"""
function compute_toy_model_channel_energies(
    b,
    Eg,
    V0,
    k0,
    d,
    epsilon_prime;
    nn::Int = 101,
    nTheta_bulk::Int = 120,
    nTheta_diag::Int = 600,
    diag_k_band_factor::Float64 = 3.0,
    l_values = -5:5,
    q_epsilon = nothing,
)
    k_array = range(0, 4 * k0, nn)
    dk = k_array[2] - k_array[1]
    one_over_L = dk / (2 * pi)
    diag_k_band = diag_k_band_factor * dk

    # Midpoint angular grids: coarse in general, dense near k ≈ p.
    dtheta_bulk = 2 * pi / nTheta_bulk
    theta_bulk = range(dtheta_bulk / 2, step = dtheta_bulk, length = nTheta_bulk)
    wtheta_bulk = fill(dtheta_bulk / (2 * pi), nTheta_bulk)

    dtheta_diag = 2 * pi / nTheta_diag
    theta_diag = range(dtheta_diag / 2, step = dtheta_diag, length = nTheta_diag)
    wtheta_diag = fill(dtheta_diag / (2 * pi), nTheta_diag)

    # q -> sqrt(q^2 + eps*k0^2) regulator for the interaction kernel.
    # If not provided, adapt eps with d*k0 so it does not over-regularize q≈0.
    local_q_epsilon =
        q_epsilon === nothing ? min(1e-6, 1e-2 / max((d * k0)^2, eps())) : Float64(q_epsilon)

    function Lambda(k1, theta1, k2, theta2)
        return exp(-0.5 * im * b * k1 * k2 * sin(theta1 - theta2)) *
               exp(
            -abs(b) * (
                (k1 * cos(theta1) - k2 * cos(theta2))^2 +
                (k1 * sin(theta1) - k2 * sin(theta2))^2
            ) / 4,
        )
    end

    function kinetic_energy_conduction(k)
        return 0.5 * (epsilon_prime * (k^2 - k0^2)^2 / k0^4 + Eg)
    end

    function V_q_original(q)
        q_prime = sqrt(q^2 + local_q_epsilon * k0^2)
        return -V0 * tanh(q_prime * d) / (k0 * q_prime)
    end

    function V_l_A(k, p, l_ang)
        theta = abs(k - p) <= diag_k_band ? theta_diag : theta_bulk
        wtheta = abs(k - p) <= diag_k_band ? wtheta_diag : wtheta_bulk

        result = 0 * im
        @inbounds for ii in eachindex(theta)
            th = theta[ii]
            lambda_k1_k2 = Lambda(k, 0, p, th)
            q = sqrt(k^2 + p^2 - 2 * k * p * cos(th))
            result += wtheta[ii] * exp(im * l_ang * th) * V_q_original(q) * lambda_k1_k2^2
        end
        return result
    end

    function V_l_A_matrix(l_val)
        V_matrix = Matrix{ComplexF64}(undef, nn, nn)
        @inbounds for ii in 1:nn
            for jj in 1:nn
                V_matrix[ii, jj] = V_l_A(k_array[ii], k_array[jj], l_val)
            end
        end
        return V_matrix
    end

    kinetic_energy_matrix = zeros(nn, nn)
    momentum_matrix = zeros(nn, nn)
    @inbounds for ii in 1:nn
        kinetic_energy_matrix[ii, ii] = 2 * kinetic_energy_conduction(k_array[ii])
        momentum_matrix[ii, ii] = k_array[ii]
    end

    channels = collect(l_values)
    energies = Vector{Float64}(undef, length(channels))

    for (idx, l_val) in enumerate(channels)
        H = kinetic_energy_matrix + one_over_L * V_l_A_matrix(l_val) * momentum_matrix
        Hh = Hermitian((H + adjoint(H)) / 2)
        energies[idx] = real(eigen(Hh).values[1])
    end

    return (l_values = channels, energies = energies)
end

"""
    eleven_channel_energies(b, Eg, V0, k0, d, epsilon_prime; kwargs...)

Convenience wrapper that always returns the 11 channel energies for `l = -5:5`.
Returns only the energy vector in that order.
"""
function eleven_channel_energies(b, Eg, V0, k0, d, epsilon_prime; kwargs...)
    result = compute_toy_model_channel_energies(
        b,
        Eg,
        V0,
        k0,
        d,
        epsilon_prime;
        l_values = -5:5,
        kwargs...,
    )
    return result.energies
end

