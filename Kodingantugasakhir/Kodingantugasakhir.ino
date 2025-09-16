#include <ModbusMaster.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <SPI.h>
#include <HardwareSerial.h>
#include <TinyGPSPlus.h>
#include <WiFi.h>
#include <HTTPClient.h>

// === Kelas SVM ===
namespace Eloquent {
    namespace ML {
        namespace Port {
            class SVM {
                public:
                    int predict(float *x) {
                        float kernels[192] = { 0 };
                        float decisions[1] = { 0 };
                        int votes[2] = { 0 };
                        kernels[0] = compute_kernel(x, -1.376444404232 , 0.281191267885 , -1.804564679368 );
                        kernels[1] = compute_kernel(x, -0.947902441216 , -1.446139109137 , -0.494820867137 );
                        kernels[2] = compute_kernel(x,   -1.437664684663  , 0.729017661927  , -0.950383932261 );
                        kernels[3] = compute_kernel(x,   -0.947902441216  , -1.446139109137  , -0.466348175567 );
                        kernels[4] = compute_kernel(x,   -1.131563282509  , 0.792992861076  , 0.644086795672 );
                        kernels[5] = compute_kernel(x,   0.94992625214  , 0.473116865332  , -1.462892380525 );
                        kernels[6] = compute_kernel(x,   -0.641801039062  , -0.870362316796  , -1.206638156393 );
                        kernels[7] = compute_kernel(x,   -1.19278356294  , 0.025290471289  , 0.273941805259 );
                        kernels[8] = compute_kernel(x,   -1.560105245525  , 0.665042462778  , -0.665657016559 );
                        kernels[9] = compute_kernel(x,   -0.45814019777  , -0.486511121903  , -0.466348175567 );
                        kernels[10] = compute_kernel(x,   -0.703021319493  , -0.294585524456  , -1.946928137219 );
                        kernels[11] = compute_kernel(x,   -1.131563282509  , -1.126263113392  , 0.587141412532 );
                        kernels[12] = compute_kernel(x,   0.154062606539  , -0.03868472786  , -1.007329315402 );
                        kernels[13] = compute_kernel(x,   -1.070343002078  , 0.984918458523  , -1.064274698542 );
                        kernels[14] = compute_kernel(x,   1.439688495586  , 0.792992861076  , -0.210093951435 );
                        kernels[15] = compute_kernel(x,   -0.886682160785  , -1.510114308286  , -0.380930100856 );
                        kernels[16] = compute_kernel(x,   -1.437664684663  , 0.537092064481  , -1.719146604658 );
                        kernels[17] = compute_kernel(x,   -0.580580758631  , -0.358560723605  , -2.00387352036 );
                        kernels[18] = compute_kernel(x,   -0.764241599924  , -1.190238312541  , -1.918455445649 );
                        kernels[19] = compute_kernel(x,   -0.703021319493  , -0.102659927009  , 0.41630526311 );
                        kernels[20] = compute_kernel(x,   1.562129056448  , 0.984918458523  , -1.918455445649 );
                        kernels[21] = compute_kernel(x,   -0.886682160785  , -0.67843671935  , 0.473250646251 );
                        kernels[22] = compute_kernel(x,   -1.009122721647  , -0.67843671935  , 0.160051038978 );
                        kernels[23] = compute_kernel(x,   -0.947902441216  , -1.446139109137  , -0.494820867137 );
                        kernels[24] = compute_kernel(x,   -0.947902441216  , -1.446139109137  , -0.466348175567 );
                        kernels[25] = compute_kernel(x,   -0.825461880355  , -0.358560723605  , -0.437875483997 );
                        kernels[26] = compute_kernel(x,   -0.886682160785  , -0.230610325307  , -0.181621259865 );
                        kernels[27] = compute_kernel(x,   0.2765031674  , 0.601067263629  , 0.046160272697 );
                        kernels[28] = compute_kernel(x,   -1.070343002078  , -1.446139109137  , 0.302414496829 );
                        kernels[29] = compute_kernel(x,   -1.682545806386  , 0.089265670438  , 0.615614104102 );
                        kernels[30] = compute_kernel(x,   -1.131563282509  , 0.025290471289  , -0.551766250278 );
                        kernels[31] = compute_kernel(x,   0.827485691278  , 0.537092064481  , -0.751075091269 );
                        kernels[32] = compute_kernel(x,   -0.947902441216  , -1.446139109137  , -0.494820867137 );
                        kernels[33] = compute_kernel(x,   -0.764241599924  , -0.806387117647  , -0.83649316598 );
                        kernels[34] = compute_kernel(x,   -0.090818515185  , 0.792992861076  , -1.434419688955 );
                        kernels[35] = compute_kernel(x,   -0.886682160785  , -0.550486321052  , -1.121220081683 );
                        kernels[36] = compute_kernel(x,   -1.254003843371  , 0.792992861076  , -0.893438549121 );
                        kernels[37] = compute_kernel(x,   0.521384289124  , 0.920943259374  , -1.377474305815 );
                        kernels[38] = compute_kernel(x,   -1.009122721647  , 0.920943259374  , -1.633728529947 );
                        kernels[39] = compute_kernel(x,   -0.886682160785  , -0.422535922754  , -1.690673913087 );
                        kernels[40] = compute_kernel(x,   -0.335699636908  , -0.67843671935  , -2.03234621193 );
                        kernels[41] = compute_kernel(x,   -0.029598234754  , 0.089265670438  , -0.665657016559 );
                        kernels[42] = compute_kernel(x,   -0.947902441216  , 0.153240869587  , -1.292056231104 );
                        kernels[43] = compute_kernel(x,   -1.560105245525  , 0.345166467034  , 0.757977561953 );
                        kernels[44] = compute_kernel(x,   -1.682545806386  , 0.984918458523  , -0.751075091269 );
                        kernels[45] = compute_kernel(x,   0.888705971709  , 0.473116865332  , -1.576783146806 );
                        kernels[46] = compute_kernel(x,   1.500908776017  , 0.920943259374  , -1.690673913087 );
                        kernels[47] = compute_kernel(x,   -1.254003843371  , 0.281191267885  , 0.558668720962 );
                        kernels[48] = compute_kernel(x,   -0.886682160785  , -0.422535922754  , 0.188523730548 );
                        kernels[49] = compute_kernel(x,   0.766265410847  , 0.920943259374  , -0.494820867137 );
                        kernels[50] = compute_kernel(x,   -1.009122721647  , -1.446139109137  , -0.494820867137 );
                        kernels[51] = compute_kernel(x,   -0.947902441216  , -1.446139109137  , -0.466348175567 );
                        kernels[52] = compute_kernel(x,   -0.886682160785  , -0.934337515945  , -0.409402792427 );
                        kernels[53] = compute_kernel(x,   1.623349336879  , 0.984918458523  , -1.405946997385 );
                        kernels[54] = compute_kernel(x,   -0.213259076046  , -0.486511121903  , -0.978856623831 );
                        kernels[55] = compute_kernel(x,   -0.947902441216  , -1.446139109137  , -0.466348175567 );
                        kernels[56] = compute_kernel(x,   -1.254003843371  , 0.473116865332  , -0.580238941848 );
                        kernels[57] = compute_kernel(x,   -1.009122721647  , 0.025290471289  , -1.035802006972 );
                        kernels[58] = compute_kernel(x,   -1.376444404232  , 0.089265670438  , -1.519837763666 );
                        kernels[59] = compute_kernel(x,   -0.45814019777  , -0.03868472786  , -1.035802006972 );
                        kernels[60] = compute_kernel(x,   -0.641801039062  , 0.984918458523  , 0.701032178813 );
                        kernels[61] = compute_kernel(x,   -1.070343002078  , -1.190238312541  , -0.323984717716 );
                        kernels[62] = compute_kernel(x,   -1.131563282509  , -0.422535922754  , -0.067730493584 );
                        kernels[63] = compute_kernel(x,   -1.009122721647  , -1.446139109137  , -0.494820867137 );
                        kernels[64] = compute_kernel(x,   -0.335699636908  , 0.153240869587  , -0.181621259865 );
                        kernels[65] = compute_kernel(x,   -0.825461880355  , -0.358560723605  , 0.444777954681 );
                        kernels[66] = compute_kernel(x,   -0.947902441216  , -1.446139109137  , -0.494820867137 );
                        kernels[67] = compute_kernel(x,   -1.131563282509  , -0.294585524456  , 0.41630526311 );
                        kernels[68] = compute_kernel(x,   -0.5193604782  , -1.062287914243  , -0.722602399699 );
                        kernels[69] = compute_kernel(x,   -0.764241599924  , -0.230610325307  , 0.615614104102 );
                        kernels[70] = compute_kernel(x,   -1.315224123801  , 0.281191267885  , 0.273941805259 );
                        kernels[71] = compute_kernel(x,   -1.437664684663  , 0.601067263629  , -0.153148568294 );
                        kernels[72] = compute_kernel(x,   -0.947902441216  , -1.446139109137  , -0.494820867137 );
                        kernels[73] = compute_kernel(x,   -1.070343002078  , 0.345166467034  , -1.605255838377 );
                        kernels[74] = compute_kernel(x,   -0.947902441216  , 0.665042462778  , -0.665657016559 );
                        kernels[75] = compute_kernel(x,   -1.621325525956  , 0.792992861076  , -0.83649316598 );
                        kernels[76] = compute_kernel(x,   -0.029598234754  , -0.486511121903  , 0.729504870383 );
                        kernels[77] = compute_kernel(x,   -0.335699636908  , 0.089265670438  , -1.97540082879 );
                        kernels[78] = compute_kernel(x,   -1.070343002078  , -0.742411918499  , -1.946928137219 );
                        kernels[79] = compute_kernel(x,   -0.580580758631  , 0.984918458523  , -1.662201221517 );
                        kernels[80] = compute_kernel(x,   -1.437664684663  , 0.856968060225  , -0.580238941848 );
                        kernels[81] = compute_kernel(x,   -1.009122721647  , -1.446139109137  , -0.494820867137 );
                        kernels[82] = compute_kernel(x,   0.827485691278  , 0.537092064481  , -0.523293558708 );
                        kernels[83] = compute_kernel(x,   -1.009122721647  , -1.446139109137  , -0.494820867137 );
                        kernels[84] = compute_kernel(x,   -0.213259076046  , -0.486511121903  , -1.719146604658 );
                        kernels[85] = compute_kernel(x,   -0.947902441216  , -1.446139109137  , -0.466348175567 );
                        kernels[86] = compute_kernel(x,   -0.825461880355  , 0.792992861076  , -0.722602399699 );
                        kernels[87] = compute_kernel(x,   -0.886682160785  , -0.67843671935  , -1.861510062509 );
                        kernels[88] = compute_kernel(x,   0.092842326108  , 0.153240869587  , 0.41630526311 );
                        kernels[89] = compute_kernel(x,   -0.5193604782  , 0.920943259374  , -0.039257802014 );
                        kernels[90] = compute_kernel(x,   -0.947902441216  , -1.446139109137  , -0.494820867137 );
                        kernels[91] = compute_kernel(x,   -1.19278356294  , 0.984918458523  , -0.77954778284 );
                        kernels[92] = compute_kernel(x,   -1.131563282509  , -0.03868472786  , -1.121220081683 );
                        kernels[93] = compute_kernel(x,   -1.498884965094  , 0.920943259374  , -0.978856623831 );
                        kernels[94] = compute_kernel(x,   -1.743766086817  , 0.665042462778  , -0.096203185154 );
                        kernels[95] = compute_kernel(x,   -0.947902441216  , -1.446139109137  , -0.466348175567 );
                        kernels[96] = compute_kernel(x,   -0.825461880355  , -0.998312715094  , -0.096203185154 );
                        kernels[97] = compute_kernel(x,   -1.498884965094  , -0.230610325307  , -1.405946997385 );
                        kernels[98] = compute_kernel(x,   0.031622045677  , -0.230610325307  , 0.3308871884 );
                        kernels[99] = compute_kernel(x,   0.337723447831  , -0.230610325307  , -1.662201221517 );
                        kernels[100] = compute_kernel(x,   -0.152038795615  , -0.614461520201  , -1.064274698542 );
                        kernels[101] = compute_kernel(x,   0.031622045677  , -0.486511121903  , -1.064274698542 );
                        kernels[102] = compute_kernel(x,   0.031622045677  , 0.665042462778  , -0.352457409286 );
                        kernels[103] = compute_kernel(x,   -0.580580758631  , -0.358560723605  , 0.103105655838 );
                        kernels[104] = compute_kernel(x,   0.031622045677  , 0.601067263629  , -1.776091987798 );
                        kernels[105] = compute_kernel(x,   -0.764241599924  , -0.166635126158  , 0.188523730548 );
                        kernels[106] = compute_kernel(x,   -0.090818515185  , -0.486511121903  , -0.153148568294 );
                        kernels[107] = compute_kernel(x,   0.092842326108  , 0.409141666183  , -1.889982754079 );
                        kernels[108] = compute_kernel(x,   0.154062606539  , 0.537092064481  , -1.605255838377 );
                        kernels[109] = compute_kernel(x,   -0.580580758631  , -1.318188710839  , 0.302414496829 );
                        kernels[110] = compute_kernel(x,   -0.45814019777  , 0.665042462778  , 0.701032178813 );
                        kernels[111] = compute_kernel(x,   -0.090818515185  , 0.984918458523  , -1.776091987798 );
                        kernels[112] = compute_kernel(x,   0.643824849985  , -0.03868472786  , -1.776091987798 );
                        kernels[113] = compute_kernel(x,   -0.45814019777  , -0.358560723605  , -0.580238941848 );
                        kernels[114] = compute_kernel(x,   0.154062606539  , 0.217216068736  , -0.096203185154 );
                        kernels[115] = compute_kernel(x,   0.092842326108  , -0.358560723605  , -1.833037370939 );
                        kernels[116] = compute_kernel(x,   -0.641801039062  , 0.601067263629  , -0.295512026146 );
                        kernels[117] = compute_kernel(x,   -0.764241599924  , -0.614461520201  , -1.064274698542 );
                        kernels[118] = compute_kernel(x,   0.398943728262  , 0.089265670438  , -0.352457409286 );
                        kernels[119] = compute_kernel(x,   0.337723447831  , 0.025290471289  , 0.530196029391 );
                        kernels[120] = compute_kernel(x,   -0.029598234754  , -0.294585524456  , -1.605255838377 );
                        kernels[121] = compute_kernel(x,   -0.641801039062  , -0.550486321052  , -1.662201221517 );
                        kernels[122] = compute_kernel(x,   -0.580580758631  , 0.920943259374  , -0.295512026146 );
                        kernels[123] = compute_kernel(x,   0.337723447831  , 0.025290471289  , 0.530196029391 );
                        kernels[124] = compute_kernel(x,   0.2765031674  , 0.281191267885  , -0.409402792427 );
                        kernels[125] = compute_kernel(x,   -0.396919917339  , 0.537092064481  , -0.523293558708 );
                        kernels[126] = compute_kernel(x,   0.21528288697  , -0.294585524456  , -1.747619296228 );
                        kernels[127] = compute_kernel(x,   -0.825461880355  , 0.473116865332  , -0.77954778284 );
                        kernels[128] = compute_kernel(x,   -0.274479356477  , 0.792992861076  , -0.77954778284 );
                        kernels[129] = compute_kernel(x,   -0.45814019777  , -0.422535922754  , -1.918455445649 );
                        kernels[130] = compute_kernel(x,   0.092842326108  , -0.358560723605  , 0.615614104102 );
                        kernels[131] = compute_kernel(x,   0.092842326108  , 0.217216068736  , -0.637184324989 );
                        kernels[132] = compute_kernel(x,   0.031622045677  , -0.03868472786  , -0.665657016559 );
                        kernels[133] = compute_kernel(x,   -0.703021319493  , 0.729017661927  , 0.757977561953 );
                        kernels[134] = compute_kernel(x,   -0.335699636908  , 0.729017661927  , -1.633728529947 );
                        kernels[135] = compute_kernel(x,   -0.335699636908  , 0.473116865332  , -1.719146604658 );
                        kernels[136] = compute_kernel(x,   -0.641801039062  , 0.984918458523  , -0.323984717716 );
                        kernels[137] = compute_kernel(x,   0.337723447831  , 0.025290471289  , 0.530196029391 );
                        kernels[138] = compute_kernel(x,   -0.029598234754  , 0.984918458523  , 0.188523730548 );
                        kernels[139] = compute_kernel(x,   0.154062606539  , 0.025290471289  , 0.615614104102 );
                        kernels[140] = compute_kernel(x,   -0.335699636908  , -0.422535922754  , -1.462892380525 );
                        kernels[141] = compute_kernel(x,   -0.5193604782  , 0.473116865332  , -0.551766250278 );
                        kernels[142] = compute_kernel(x,   -0.580580758631  , -0.934337515945  , -0.893438549121 );
                        kernels[143] = compute_kernel(x,   0.337723447831  , 0.025290471289  , 0.530196029391 );
                        kernels[144] = compute_kernel(x,   0.337723447831  , 0.025290471289  , 0.530196029391 );
                        kernels[145] = compute_kernel(x,   -0.45814019777  , 0.537092064481  , -0.751075091269 );
                        kernels[146] = compute_kernel(x,   0.031622045677  , 0.281191267885  , -1.747619296228 );
                        kernels[147] = compute_kernel(x,   0.521384289124  , 0.217216068736  , -1.776091987798 );
                        kernels[148] = compute_kernel(x,   0.337723447831  , 0.025290471289  , 0.530196029391 );
                        kernels[149] = compute_kernel(x,   0.2765031674  , 0.217216068736  , 0.273941805259 );
                        kernels[150] = compute_kernel(x,   -0.45814019777  , -0.358560723605  , -0.893438549121 );
                        kernels[151] = compute_kernel(x,   -0.45814019777  , -0.998312715094  , -1.918455445649 );
                        kernels[152] = compute_kernel(x,   -0.090818515185  , -0.486511121903  , 0.786450253523 );
                        kernels[153] = compute_kernel(x,   -0.152038795615  , 0.473116865332  , -1.377474305815 );
                        kernels[154] = compute_kernel(x,   0.337723447831  , 0.025290471289  , 0.530196029391 );
                        kernels[155] = compute_kernel(x,   0.154062606539  , -0.358560723605  , -1.092747390112 );
                        kernels[156] = compute_kernel(x,   -0.5193604782  , -0.422535922754  , -0.181621259865 );
                        kernels[157] = compute_kernel(x,   -0.641801039062  , -0.934337515945  , 0.216996422119 );
                        kernels[158] = compute_kernel(x,   0.337723447831  , 0.281191267885  , -1.519837763666 );
                        kernels[159] = compute_kernel(x,   -0.029598234754  , -0.03868472786  , -1.434419688955 );
                        kernels[160] = compute_kernel(x,   0.337723447831  , 0.025290471289  , 0.530196029391 );
                        kernels[161] = compute_kernel(x,   0.337723447831  , 0.025290471289  , 0.530196029391 );
                        kernels[162] = compute_kernel(x,   -0.152038795615  , -0.742411918499  , -0.096203185154 );
                        kernels[163] = compute_kernel(x,   -0.5193604782  , 0.409141666183  , -0.551766250278 );
                        kernels[164] = compute_kernel(x,   0.154062606539  , 0.601067263629  , -1.662201221517 );
                        kernels[165] = compute_kernel(x,   0.154062606539  , 0.729017661927  , -0.238566643005 );
                        kernels[166] = compute_kernel(x,   -0.45814019777  , -1.126263113392  , -1.719146604658 );
                        kernels[167] = compute_kernel(x,   0.337723447831  , 0.025290471289  , 0.530196029391 );
                        kernels[168] = compute_kernel(x,   0.092842326108  , 0.729017661927  , -0.409402792427 );
                        kernels[169] = compute_kernel(x,   -0.090818515185  , 0.345166467034  , -2.00387352036 );
                        kernels[170] = compute_kernel(x,   -0.152038795615  , 0.345166467034  , -1.833037370939 );
                        kernels[171] = compute_kernel(x,   -0.274479356477  , 0.217216068736  , -0.86496585755 );
                        kernels[172] = compute_kernel(x,   0.092842326108  , 0.153240869587  , 0.273941805259 );
                        kernels[173] = compute_kernel(x,   -0.274479356477  , -0.294585524456  , -0.181621259865 );
                        kernels[174] = compute_kernel(x,   0.337723447831  , 0.025290471289  , 0.530196029391 );
                        kernels[175] = compute_kernel(x,   -0.396919917339  , 0.409141666183  , -1.121220081683 );
                        kernels[176] = compute_kernel(x,   -1.560105245525  , -0.102659927009  , -0.494820867137 );
                        kernels[177] = compute_kernel(x,   0.092842326108  , 0.537092064481  , 0.103105655838 );
                        kernels[178] = compute_kernel(x,   0.21528288697  , 0.409141666183  , -1.263583539534 );
                        kernels[179] = compute_kernel(x,   0.337723447831  , 0.025290471289  , 0.530196029391 );
                        kernels[180] = compute_kernel(x,   0.154062606539  , 0.601067263629  , -0.978856623831 );
                        kernels[181] = compute_kernel(x,   0.092842326108  , 0.345166467034  , -0.010785110443 );
                        kernels[182] = compute_kernel(x,   0.21528288697  , 0.345166467034  , 0.3308871884 );
                        kernels[183] = compute_kernel(x,   0.092842326108  , 0.153240869587  , -1.206638156393 );
                        kernels[184] = compute_kernel(x,   0.031622045677  , 0.856968060225  , -0.978856623831 );
                        kernels[185] = compute_kernel(x,   -0.090818515185  , -0.230610325307  , -1.97540082879 );
                        kernels[186] = compute_kernel(x,   -0.090818515185  , -0.550486321052  , -0.751075091269 );
                        kernels[187] = compute_kernel(x,   -0.886682160785  , -1.510114308286  , -1.719146604658 );
                        kernels[188] = compute_kernel(x,   -0.090818515185  , -0.550486321052  , 0.131578347408 );
                        kernels[189] = compute_kernel(x,   -0.396919917339  , 0.792992861076  , 0.188523730548 );
                        kernels[190] = compute_kernel(x,   -1.19278356294  , -0.358560723605  , -1.576783146806 );
                        kernels[191] = compute_kernel(x,   -0.703021319493  , -0.742411918499  , 0.216996422119 );
                        float decision = -0.512414937527;
                        decision = decision - ( + kernels[0] * -10.0 + kernels[1] * -10.0 + kernels[2] * -10.0 + kernels[3] * -10.0 + kernels[4] * -10.0 + kernels[5] * -10.0 + kernels[6] * -10.0 + kernels[7] * -10.0 + kernels[8] * -10.0 + kernels[9] * -10.0 + kernels[10] * -10.0 + kernels[11] * -10.0 + kernels[12] * -10.0 + kernels[13] * -10.0 + kernels[14] * -10.0 + kernels[15] * -10.0 + kernels[16] * -10.0 + kernels[17] * -10.0 + kernels[18] * -10.0 + kernels[19] * -10.0 + kernels[20] * -10.0 + kernels[21] * -10.0 + kernels[22] * -10.0 + kernels[23] * -10.0 + kernels[24] * -10.0 + kernels[25] * -10.0 + kernels[26] * -10.0 + kernels[27] * -10.0 + kernels[28] * -10.0 + kernels[29] * -0.673797083579 + kernels[30] * -10.0 + kernels[31] * -10.0 + kernels[32] * -10.0 + kernels[33] * -10.0 + kernels[34] * -10.0 + kernels[35] * -10.0 + kernels[36] * -10.0 + kernels[37] * -10.0 + kernels[38] * -10.0 + kernels[39] * -10.0 + kernels[40] * -10.0 + kernels[41] * -10.0 + kernels[42] * -10.0 + kernels[43] * -10.0 + kernels[44] * -10.0 + kernels[45] * -10.0 + kernels[46] * -10.0 + kernels[47] * -10.0 + kernels[48] * -10.0 + kernels[49] * -10.0 + kernels[50] * -3.205196440664 + kernels[51] * -10.0 + kernels[52] * -10.0 + kernels[53] * -10.0 + kernels[54] * -10.0 + kernels[55] * -10.0 + kernels[56] * -10.0 + kernels[57] * -10.0 + kernels[58] * -10.0 + kernels[59] * -10.0 + kernels[60] * -10.0 + kernels[61] * -10.0 + kernels[62] * -10.0 + kernels[63] * -10.0 + kernels[64] * -10.0 + kernels[65] * -10.0 + kernels[66] * -10.0 + kernels[67] * -10.0 + kernels[68] * -10.0 + kernels[69] * -10.0 + kernels[70] * -10.0 + kernels[71] * -10.0 + kernels[72] * -10.0 + kernels[73] * -10.0 + kernels[74] * -10.0 + kernels[75] * -10.0 + kernels[76] * -10.0 + kernels[77] * -10.0 + kernels[78] * -10.0 + kernels[79] * -10.0 + kernels[80] * -10.0 + kernels[81] * -10.0 + kernels[82] * -10.0 + kernels[83] * -10.0 + kernels[84] * -10.0 + kernels[85] * -10.0 + kernels[86] * -10.0 + kernels[87] * -10.0 + kernels[88] * -10.0 + kernels[89] * -10.0 + kernels[90] * -10.0 + kernels[91] * -10.0 + kernels[92] * -10.0 + kernels[93] * -10.0 + kernels[94] * -10.0 + kernels[95] * -10.0 );
                        decision = decision - ( + kernels[96] * 10.0 + kernels[97] * 10.0 + kernels[98] * 10.0 + kernels[99] * 10.0 + kernels[100] * 10.0 + kernels[101] * 10.0 + kernels[102] * 10.0 + kernels[103] * 10.0 + kernels[104] * 10.0 + kernels[105] * 10.0 + kernels[106] * 10.0 + kernels[107] * 10.0 + kernels[108] * 10.0 + kernels[109] * 10.0 + kernels[110] * 10.0 + kernels[111] * 10.0 + kernels[112] * 0.978872880333 + kernels[113] * 10.0 + kernels[114] * 10.0 + kernels[115] * 10.0 + kernels[116] * 10.0 + kernels[117] * 10.0 + kernels[118] * 10.0 + kernels[119] * 3.205196440664 + kernels[120] * 10.0 + kernels[121] * 10.0 + kernels[122] * 10.0 + kernels[123] * 10.0 + kernels[124] * 10.0 + kernels[125] * 10.0 + kernels[126] * 10.0 + kernels[127] * 10.0 + kernels[128] * 10.0 + kernels[129] * 10.0 + kernels[130] * 10.0 + kernels[131] * 10.0 + kernels[132] * 10.0 + kernels[133] * 10.0 + kernels[134] * 10.0 + kernels[135] * 10.0 + kernels[136] * 10.0 + kernels[137] * 10.0 + kernels[138] * 10.0 + kernels[139] * 10.0 + kernels[140] * 10.0 + kernels[141] * 10.0 + kernels[142] * 10.0 + kernels[143] * 10.0 + kernels[144] * 10.0 + kernels[145] * 10.0 + kernels[146] * 10.0 + kernels[147] * 10.0 + kernels[148] * 10.0 + kernels[149] * 10.0 + kernels[150] * 10.0 + kernels[151] * 10.0 + kernels[152] * 10.0 + kernels[153] * 10.0 + kernels[154] * 10.0 + kernels[155] * 10.0 + kernels[156] * 10.0 + kernels[157] * 10.0 + kernels[158] * 10.0 + kernels[159] * 10.0 + kernels[160] * 10.0 + kernels[161] * 10.0 + kernels[162] * 10.0 + kernels[163] * 10.0 + kernels[164] * 10.0 + kernels[165] * 10.0 + kernels[166] * 10.0 + kernels[167] * 10.0 + kernels[168] * 10.0 + kernels[169] * 10.0 + kernels[170] * 10.0 + kernels[171] * 10.0 + kernels[172] * 10.0 + kernels[173] * 10.0 + kernels[174] * 10.0 + kernels[175] * 10.0 + kernels[176] * 10.0 + kernels[177] * 10.0 + kernels[178] * 10.0 + kernels[179] * 9.694924203246 + kernels[180] * 10.0 + kernels[181] * 10.0 + kernels[182] * 10.0 + kernels[183] * 10.0 + kernels[184] * 10.0 + kernels[185] * 10.0 + kernels[186] * 10.0 + kernels[187] * 10.0 + kernels[188] * 10.0 + kernels[189] * 10.0 + kernels[190] * 10.0 + kernels[191] * 10.0 );
                        return decision > 0 ? 0 : 1;
                    }
                protected:
                    float compute_kernel(float *x, ...) {
                        va_list w;
                        va_start(w, 3);
                        float kernel = 0.0;
                        for (uint16_t i = 0; i < 3; i++) {
                            kernel += pow(x[i] - va_arg(w, double), 2);
                        }
                        va_end(w);
                        return exp(-0.001 * kernel);
                    }
            };
        }
    }
}

// === Konfigurasi WiFi dan InfluxDB ===
const char* ssid = "Ryl";
const char* password = "12345678";
const char* influxUrl = "https://us-east-1-1.aws.cloud2.influxdata.com/api/v2/write?org=9a3d9ea5ef301b0b&bucket=Sawit&precision=s";
const char* influxToken = "UYKDitSKtphOnDIVWtglVxpQ-vSBU5oyB_R9k3JEDNqPfJIvOoqJJuuk3eYPis5BHs4jy4KmTTl5EchXoqog7Q==";

// === Konfigurasi RS485 untuk Sensor NPK ===
#define RXD2 16
#define TXD2 17
#define RS485_DE 33
#define RS485_RE 32

// === Konfigurasi GPS ===
#define GPS_RX 13
#define GPS_TX 4
HardwareSerial gpsSerial(1);
TinyGPSPlus gps;

// === Konfigurasi OLED ===
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

// === Modbus ===
ModbusMaster node;

// === Tabel Kalibrasi ===
const float calTableKelembapan[][2] = {
    {28, 0}, {30, 10}, {37, 20}, {86, 30}, {153, 40},
    {405, 50}, {526, 60}, {625, 70}, {713, 80}, {799, 90}, {850, 100}
};
const int calTableNitrogen[][2] = {
    {0, 0}, {3, 3}, {23, 8}, {44, 20}, {108, 40}, {144, 55}, {166, 62},
    {213, 94}, {214, 74}, {313, 94}, {336, 112}, {375, 112}, {420, 144},
    {483, 144}, {572, 165}, {600, 195}, {630, 235}
};
const int calTablePhosphor[][2] = {
    {0, 0}, {97, 10}, {216, 35}, {414, 70}, {558, 95}, {784, 124}, {917, 137},
    {1004, 150}, {1058, 158}, {1143, 164}, {1414, 195}, {1524, 237}, {1596, 273},
    {1637, 289}, {1754, 358}, {1800, 399}
};
const int calTableKalium[][2] = {
    {0, 0}, {58, 13}, {100, 27}, {140, 61}, {257, 95}, {314, 120}, {428, 182},
    {487, 194}, {669, 245}, {763, 272}, {804, 288}, {916, 321}, {955, 338},
    {1017, 351}, {1118, 375}, {1245, 406}, {1444, 418}, {1504, 427}, {1555, 449}
};

// === Fungsi Normalisasi (Min-Max Scaling) ===
float normalize(float value, float minVal, float maxVal, float newMin, float newMax) {
    return newMin + (value - minVal) * (newMax - newMin) / (maxVal - minVal);
}

// === Fungsi Kalibrasi ===
float kalibrasiKelembapan(float raw) {
    int size = sizeof(calTableKelembapan)/sizeof(calTableKelembapan[0]);
    if (raw <= calTableKelembapan[0][0]) return calTableKelembapan[0][1];
    if (raw >= calTableKelembapan[size-1][0]) return calTableKelembapan[size-1][1];
    for (int i=0; i<size-1; i++) {
        if (raw >= calTableKelembapan[i][0] && raw <= calTableKelembapan[i+1][0]) {
            return calTableKelembapan[i][1] + ((raw-calTableKelembapan[i][0]) *
                   (calTableKelembapan[i+1][1]-calTableKelembapan[i][1])) /
                   (calTableKelembapan[i+1][0]-calTableKelembapan[i][0]);
        }
    }
    return raw;
}

int kalibrasi(int raw, const int table[][2], int size) {
    if (raw <= table[0][0]) return table[0][1];
    if (raw >= table[size-1][0]) return table[size-1][1];
    for (int i=0; i<size-1; i++) {
        if (raw >= table[i][0] && raw <= table[i+1][0]) {
            return table[i][1] + ((float)(raw-table[i][0])*(table[i+1][1]-table[i][1]))/(table[i+1][0]-table[i][0]);
        }
    }
    return 0;
}

// === Fungsi Modbus ===
void preTransmission() {
    digitalWrite(RS485_RE, HIGH);
    digitalWrite(RS485_DE, HIGH);
}

void postTransmission() {
    digitalWrite(RS485_DE, LOW);
    digitalWrite(RS485_RE, LOW);
}

// === Kirim Data ke InfluxDB ===
void kirimKeInflux(float pH, float kelembapan, int N, int P, int K, double lat, double lng, String status) {
    if (WiFi.status() == WL_CONNECTED) {
        HTTPClient http;
        String data = "sensor_difelix ";
        data += "pH=" + String(pH, 2) + ",";
        data += "kelembapan=" + String(kelembapan, 2) + ",";
        data += "N=" + String(N) + ",";
        data += "P=" + String(P) + ",";
        data += "K=" + String(K) + ",";
        data += "latitude=" + String(lat, 6) + ",";
        data += "longitude=" + String(lng, 6) + ",";
        data += "status=\"" + status + "\"";
        http.begin(influxUrl);
        http.addHeader("Authorization", "Token " + String(influxToken));
        http.addHeader("Content-Type", "text/plain");
        int code = http.POST(data);
        Serial.print("Kode respons HTTP: ");
        Serial.println(code);
        http.end();
    } else {
        Serial.println("WiFi tidak terhubung");
    }
}

// === Setup ===
void setup() {
    Serial.begin(115200);
    Serial2.begin(4800, SERIAL_8N1, RXD2, TXD2);
    gpsSerial.begin(9600, SERIAL_8N1, GPS_RX, GPS_TX);
    pinMode(RS485_DE, OUTPUT);
    pinMode(RS485_RE, OUTPUT);
    digitalWrite(RS485_DE, LOW);
    digitalWrite(RS485_RE, LOW);
    node.begin(1, Serial2);
    node.preTransmission(preTransmission);
    node.postTransmission(postTransmission);
    // Inisialisasi OLED
    if(!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
        Serial.println("OLED gagal");
        while(1);
    }
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(WHITE);
    display.setCursor(0,0);
    display.println("Inisialisasi...");
    display.display();
    // Koneksi WiFi
    WiFi.begin(ssid, password);
    Serial.print("Menghubungkan ke WiFi");
    while(WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }
    Serial.println("\nWiFi terhubung");
    delay(2000);
}

// === Loop ===
void loop() {
    // Baca data GPS
    while(gpsSerial.available()) {
        gps.encode(gpsSerial.read());
    }
    double lat = gps.location.isValid() ? gps.location.lat() : 0.0;
    double lng = gps.location.isValid() ? gps.location.lng() : 0.0;

    // Baca data sensor NPK melalui Modbus
    uint8_t result = node.readHoldingRegisters(0x0000, 7);
  
    if(result == node.ku8MBSuccess) {
        uint16_t data[7];
        for(int i=0; i<7; i++) data[i] = node.getResponseBuffer(i);
        // Kalibrasi data sensor
        float kelembapan = kalibrasiKelembapan(data[0]);
        float pH = data[3]/10.0;
        int nitrogen = kalibrasi(data[4], calTableNitrogen, sizeof(calTableNitrogen)/sizeof(calTableNitrogen[0]));
        int phosphor = kalibrasi(data[5], calTablePhosphor, sizeof(calTablePhosphor)/sizeof(calTablePhosphor[0]));
        int kalium = kalibrasi(data[6], calTableKalium, sizeof(calTableKalium)/sizeof(calTableKalium[0]));

        // Normalisasi data NPK untuk SVM
        float normalizedN = normalize(nitrogen, 0, 235, -2, 2); // Asumsi rentang N: 0-235 mg/kg
        float normalizedP = normalize(phosphor, 0, 399, -2, 2); // Asumsi rentang P: 0-399 mg/kg
        float normalizedK = normalize(kalium, 0, 449, -2, 2); // Asumsi rentang K: 0-449 mg/kg
        float input[3] = {normalizedN, normalizedP, normalizedK};

        // Prediksi menggunakan SVM
        Eloquent::ML::Port::SVM svm;
        int prediksi = svm.predict(input);
        String status = (prediksi == 1) ? "Subur" : "Tidak Subur";

        // Tampilkan data di OLED
        display.clearDisplay();
        display.setCursor(0,0);
        display.println("Data Sensor Tanah");
        display.setCursor(0,12);
        display.printf("N:%d P:%d K:%d", nitrogen, phosphor, kalium);
        display.setCursor(0,24);
        display.printf("pH:%.1f Kelemb:%.1f%%", pH, kelembapan);
        display.setCursor(0,36);
        display.printf("Status: %s", status.c_str());
        if(gps.location.isValid()) {
            display.setCursor(0,48);
            display.printf("GPS:%.5f,%.5f", lat, lng);
        }
        display.display();

        // Kirim data ke InfluxDB
        kirimKeInflux(pH, kelembapan, nitrogen, phosphor, kalium, lat, lng, status);
    } else {
        Serial.print("Gagal membaca sensor. Kode error: ");
        Serial.println(result);
    }
    delay(300000);
}