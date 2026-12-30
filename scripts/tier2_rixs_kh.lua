-- Direct KH sum in ordinary Lua. Input dip[n][i] holds the real and
-- imaginary parts of z and y in order. Output rows are omega-major.
local function levels(name, values)
    local file = assert(io.open(name .. ".dat", "w"))
    for _, e in ipairs(values) do file:write(string.format("%.17g\n",e)) end
    file:close()
end
levels("initial", ei)
levels("intermediate", en)
local function component(t, ch)
    if ch == "z" then return t[1], t[2] end
    if ch == "y" then return t[3], t[4] end
    local sign = ch == "L" and 1 or -1
    return (t[1]-sign*t[4])/math.sqrt(2), (t[2]+sign*t[3])/math.sqrt(2)
end
local function lorentz(x, width)
    return width / (math.pi*(x*x + width*width))
end
local out = assert(io.open("map.dat","w"))
local xas = assert(io.open("xas.dat","w"))
local channels = {"zz","zy","LL","LR"}
for _,w in ipairs(incident) do
    local absorption = 0
    local grid = {}
    for j=1,#loss do grid[j]={0,0,0,0} end
    for g=1,3 do
        for n=1,#en do
            local p = dip[n][g]
            absorption = absorption + (p[1]^2+p[2]^2)*lorentz(w-(en[n]-ei[g]),core_hwhm)/3
        end
        for channel, label in ipairs(channels) do
            local cin, cout = label:sub(1,1), label:sub(2,2)
            local real, imag = {}, {}
            for n=1,#en do
                local u,v = component(dip[n][g],cin)
                local gap = w-(en[n]-ei[g])
                local den = gap^2 + core_hwhm^2
                real[n] = (gap*u + core_hwhm*v)/den
                imag[n] = (gap*v - core_hwhm*u)/den
            end
            for f=1,#ei do
                local a,b = 0,0
                for n=1,#en do
                    local u,v = component(dip[n][f],cout)
                    a = a + u*real[n] + v*imag[n]
                    b = b + u*imag[n] - v*real[n]
                end
                local intensity = (a*a+b*b)/3
                for j,x in ipairs(loss) do
                    grid[j][channel] = grid[j][channel] + intensity*lorentz(x-(ei[f]-ei[g]), loss_hwhm)
                end
            end
        end
    end
    xas:write(string.format("%.17g %.17g\n", w, absorption))
    for j,x in ipairs(loss) do
        local r = grid[j]
        out:write(string.format("%.17g %.17g %.17g %.17g %.17g %.17g\n",
                                w,x,r[1],r[2],r[3],r[4]))
    end
end
xas:close()
out:close()
