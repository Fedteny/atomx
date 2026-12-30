-- Native Quanty operator and eigensystem setup. The Python driver prepends
-- frozen scalar parameters and appends tier2_rixs_kh.lua.
local pU, pD = {1,3,5}, {0,2,4}
local dU, dD = {7,9,11,13,15}, {6,8,10,12,14}
local cf = PotentialExpandedOnClm("Oh", 2, {0.6,-0.4})
local H = NewOperator("U", 16, dU, dD, {F0,F2,F4})
H = H + NewOperator("U", 16, pU, pD, dU, dD, {F0pd,F2pd}, {G1pd,G3pd})
H = H + ten_dq * NewOperator("CF", 16, dU, dD, cf)
H = H + zeta_d * NewOperator("ldots", 16, dU, dD)
H = H + zeta_p * NewOperator("ldots", 16, pU, pD)

local function sector(np, count)
    local r = {16,0, {"1111110000000000",np,np}, {"0000001111111111",14-np,14-np}}
    local states = Eigensystem(H, r, count)
    assert(#states == count)
    local energies = {}
    for i, psi in ipairs(states) do
        -- p occupation is constant within each sector.
        energies[i] = Complex.Re(psi * H * psi) + np * eps_p
    end
    return energies, states
end
local ei, gs = sector(6,45)
local en, mid = sector(5,60)
local Z = NewOperator("CF", 16, dU,dD,pU,pD, {{1,0,1}})
local Y = NewOperator("CF", 16, dU,dD,pU,pD,
                      {{1,-1,I/math.sqrt(2)}, {1,1,I/math.sqrt(2)}})
local dip = {}
for n, psi in ipairs(mid) do
    dip[n] = {}
    for f, phi in ipairs(gs) do
        local z, y = psi * Z * phi, psi * Y * phi
        dip[n][f] = {Complex.Re(z), Complex.Im(z), Complex.Re(y), Complex.Im(y)}
    end
end
