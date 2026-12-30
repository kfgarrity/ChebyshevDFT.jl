
atoms = Dict()

atoms["H" ] =  1
atoms["He" ] = 2

atoms["Li"] =  3
atoms["Be"] =  4
atoms["B" ] =  5
atoms["C" ] =  6
atoms["N" ] =  7
atoms["O" ] =  8
atoms["F" ] =  9
atoms["Ne"] = 10

atoms["Na"] =  11
atoms["Mg"] =  12
atoms["Al"] =  13
atoms["Si"] =  14
atoms["P" ] =  15
atoms["S" ] =  16
atoms["Cl"] =  17
atoms["Ar" ] = 18

atoms["K" ] =  19
atoms["Ca"] =  20
atoms["Sc"] =  21
atoms["Ti"] =  22
atoms["V" ] =  23
atoms["Cr"] =  24
atoms["Mn"] =  25
atoms["Fe"] =  26
atoms["Co"] =  27
atoms["Ni"] =  28
atoms["Cu"] =  29
atoms["Zn"] =  30
atoms["Ga"] =  31
atoms["Ge"] =  32
atoms["As"] =  33
atoms["Se"] =  34
atoms["Br"] =  35
atoms["Kr" ] = 36

atoms["Rb"] =  37
atoms["Sr"] =  38
atoms["Y" ] =  39
atoms["Zr"] =  40
atoms["Nb"] =  41
atoms["Mo"] =  42
atoms["Tc"] =  43
atoms["Ru"] =  44
atoms["Rh"] =  45
atoms["Pd"] =  46
atoms["Ag"] =  47
atoms["Cd"] =  48
atoms["In"] =  49
atoms["Sn"] =  50
atoms["Sb"] =  51
atoms["Te"] =  52
atoms["I" ] =  53
atoms["Xe"] =  54
atoms["Cs"] =  55
atoms["Ba"] =  56
atoms["La"] =  57
atoms["Ce"] =  58
atoms["Pr"] =  59
atoms["Nd"] =  60
atoms["Pm"] =  61
atoms["Sm"] = 62
atoms["Eu"] = 63
atoms["Gd"] = 64
atoms["Tb"] = 65
atoms["Dy"] = 66
atoms["Ho"] = 67
atoms["Er"] = 68
atoms["Tm"] = 69
atoms["Yb"] = 70
atoms["Lu"] = 71
atoms["Hf"] =  72
atoms["Ta"] =  73
atoms["W" ] =  74
atoms["Re"] =  75
atoms["Os"] =  76
atoms["Ir"] =  77
atoms["Pt"] =  78
atoms["Au"] =  79
atoms["Hg"] =  80
atoms["Tl"] =  81
atoms["Pb"] =  82
atoms["Bi"] =  83
atoms["Po"] =  84
atoms["At"] =  85
atoms["Rn"] =  86


zatoms = Dict()
for k in keys(atoms)
    atoms[Symbol(k)] = atoms[k]
    zatoms[atoms[k]] = Symbol(k)
    
end
    
