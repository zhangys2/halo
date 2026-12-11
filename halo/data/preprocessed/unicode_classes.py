"""Precomputed Unicode property classes for the byte-level BPE class table.

The native encoder's class table enumerates all 1,114,112 code points through five property regexes,
which costs about 0.6 s on a slow host once per run. The result depends only on those regexes and the
regex engine's Unicode data, not on the tokenizer, so it is committed here and returned whenever the
running interpreter and tokenizers match the recorded versions. Otherwise ``table`` returns ``None``
and the encoder rebuilds the table from the regexes.
"""

import base64
import unicodedata
import zlib

import tokenizers

# The interpreter and tokenizers versions the committed table was generated against.
_VERSIONS = ("15.0.0", "0.23.1")
# SHA-256 of the uncompressed table, so regeneration can prove it matches.
_SHA256 = "2169df77a961b21f50eca82da3950060c2b62183d789bb546c019222bc8000e7"
# zlib-compressed, base85-encoded table.
_CLASSES = (
    "c-rmVS#qN|002-"
    "`Q8xL^QRXOfq&fQ7tYQ%oU^|ZUUb;J80If)3X%s@|`=9Ucf5O7Q)3^V94Z2S*N$vO7q;ad?A!+=o?tb4wzOVXKhkGPaVRyfi"
    "VfQaC2Y>P(WPZA}x)=99_ibD*<D2VcSnSe=(0<jtxYqY&>YIL@k~sC@U9QJ}x}0lcap@vG`R<&0>$`=fZp_|~;*aW3FX~tIV"
    ")s0%!{t_k@2L#kPSVuZ=HF|wDql)6x2;1P^}1asbY-{S-"
    "m=WsrV!=KfuD1G;qISMmQ6!*Rh&_WDrC6*w0|b`eO>=`*b;9%v%R_17*6|(+d}p8g?dOq`}-"
    "cZ(7qVs)8xb=Gjb8!Dva>76h)!TVmwJt;YPZu5JED_%~Ip?!@FgD*$Qp;{pRvv+IUBCJyrdxuHZKvE|Zlo>%}(j`4H^|Yxy+"
    "hQ2TcygW5i<UAT(td6Q>j{<V1>7UAF5>-"
    "Wbxv}=X9eaMI3{|Q~zw&m4sDGV*q5Z7rfZE~iXHaKAtNKyFH^fwV{!><?hbC&<(jy|rrFaMX}$La6Wl*s>3&*E|0%9#IsINi"
    "#jf7O1o9Ov};-&gY?{Z*=!m;~K#p&<L0pU3GR!|yg4`qnj-"
    "|3h|6^1m$nP!N6?3ShDSRrB<hRKL{*U=jY%##LjZJPm)|5KQZTT)1^MBf?l&`y!8q1yLtH$^Tg^zPs70>y`1r5L}{~rFHduE"
    "9XP}RTXz+{rJ8PYvE@HJ7Hx2FsnjeYem;&aJy7;_ehPv5?$213o9B2hDmdO$jR|tJumNQ{4n;Bb<`^^I^1dR8TS<T1QrgrFW"
    "q5O*l}pm9D&t5YS3LrooAT6-@E?VaKeMqaVkebyo;_jBq6Ld5wXit^!rJ8;xP*>D)-"
    "`}@9o|)JT&wW9VRFHze&fMKCs<bKiR*AcEERL_?0;a(GLsSgSnNF_s00F8Fj4p=TE5%<MvAq!K+8shvNJX^WoO&@T>SN%=CQ"
    "p-t=rQzvyPpjQ@u8ojhF?G8MHdte<t^>CxTe-y<i0k|&U|``0p(+0bVJ?Kt0;jPc&~XDg%UgPDEti^l7h>)!EBv+!yomO9B-"
    "#fOmfzVq|vj}?lqaqS825!a*M@8|5**#jX>u5b1AaI7Em>tDI$!=?R6t>3R#w*A@r(7kUigvamO?S<}rT))RF^3&zNN1N?r_"
    "x1PA=5?|BS9JdQ-ePQyHx8W7C_iU19AWim4*Dzb?N!<67KW}Un+$KtpxK+-"
    "Ty7WWFW_BQ5A!lE*FERU;1~Hi;T17aLcH5vA%B2Zc)|UDm+`i|OMfG4cYu5DKGfo4ye_G?m(3CH*bJ8*|A%&+>+$oCiObDZ?"
    "gZuX?vs7LtH+)&tL-tL<-4t9U-_X*S6{m7+1*O^tP2F~4H%~`<d$CP-Is<ZUoY)4y!`y^+50`pN2+DZg`H#B-"
    "J@P(<%e=n8UO$Q007{<xc&nG000000000000000000000000$*30KJ^!(d-"
    "{?9)eXWCpZo_#Yh*Uc2N(d@(Z=F+#tACs`JXcpUj)o7l=>&dyO>u6%^Yc%_H7f`(sMmu}<Wo6Fn?xXw6)|dNS)&1wGq}{W&z"
    "IG|By1#WQuZMY}t6}=pbI*^SOn`l$gtum~p3e-"
    "sTz0JLx5!s<{mzG&OmA{d?OaBTF*=z1S>evpU(ZT*mfmnS)OhRnk5|KAZ)vJSW#6vWt$O=a)f@ZpB>b@i<6N6|1mo|-"
    "{Oi|p%{s%oZj;vs+fj01NBIB%000000000000$M^Pk!iD-"
    "T(jq000000Pq3aUGmyHS$^iOnY8{{ee;jn$`L)Fa2oT_{Tu4;&l{ynHT%J`_^CbQNPBmGpMH{REBF1O_BOn2@hzT@87@ha24"
    "wB|pD)-YL;3-xWtC#tsI7;y{#nS>-"
    "nZ_5*NeTt;T2OG>9+Lp!B6$(<F9c3rq(J`1i8&kifVO%;l+;nJT|3|=ndlSg!RgmbSd<}=MnEJ%=r#e64&i!dD=kltyX6nnm"
    "C&CXpg_+=+Bc9#@`Q!k1^c2z9W~zxt=iF^QL>^2e!ZM!|-=S;=b<2e@DnXRexBZFrU-"
    "i=KlUAber7>zodWo+4B!=0^;ZS_i^4g45|AE!-sJ$f{?9|&9c+(^+@_|YvnrM()<hC-R)4`kIDa#-Tyc0|D-"
    "|}*Q<l||7GLvgW+HHTRVTV$0S2bM{B9$!}<In$tZX8-DD3HKTPf@Xh#KW3Sn8%j@P~H+$&MxZtpMA36jiCx?Q^t?ynndLvC-"
    "a4o<O@J}tCe;O*Qk<wdX&?&?8ou6<gWA83DaXIqI=RI;sR<a9j$m(v;bIT@;WKBG{lieodsLQ%k7?3>g)p#SN{pCKKWWBt`4"
    "%4_pOh4^qg*`?3Vdflh48n)d29ZNPkxbME|VldxZ;sDA=;bBbJJ*X;-"
    "^Qz4!M9MTSkJ$O6S~$z!D%&`p5BeT>sFUY!KkNEqRN=Ny$dAL`C+B~NTeJQ7e>CViJ02^GN$wzL-hd>|AO4B!-"
    "w(bN^pN9&++aUb9io<hax59P^Pq3<t7bmBaH9SfAK!+9EyTUA*xLSlV#MMQCIi=MWqZ}RmSxtkyvgzEuiJk!*EdTp{;d>Jn7"
    "6}4qyM5S9@VPwq_(GEmtSoF+CkT_lU3XKTeA6~VcG28IK6*N>QB>z7hVKkG_he>7o#KH=cK1(e{=sEe99%ppFBVNXdl`B=w$"
    "%_c+vHs(}PvVS-{a_-70fwP>ulr0Km^5%F6~GRhIw&00000;HPb0)>=M?#Pc`+`27A4w(t1KEtP!U+=F7VZ~I%%-"
    "z_u$4{r0DpQ89|KH@wTxEASy+t2WM&+~i2^I2b-IS+0TtGYU-i_YS)spr!-"
    "eg5nG(V03j000000Qelv{{x@hy6w39>sAH;000000001ff#z11{+5^VCB-"
    ")r)w%p#EaHC4Uw)Su0KkVG54>`?HUDHj7@K@Ke^?m+002M%^LG*3`;`9e$M-"
    "|3k`0w@UiF4o`Hj43;@+Y?UvJrebaIhI`0v#H9GST#yG}T;&RRIP*xh0n+Fv&zUMCE}gtOta8y+*Ge-ZNQbjy!98BXMzbrLq"
    "}X*$0{Cd5x$^SaU6yn8dmuNePM#=D0nxeBuZL$x((GSCK|Wb8)k^?}E@&?mS5A$_VN^xrniKlzU9m$&bGqu*u9@WFH><(Bg2"
    "mPd7}{O$#3<okE)&tEA2+#XQd0si9t5EB32FMP;<<QgjV-owPp<?IaB*K0o}n4a%d_h8}cxX}Im`my+gk2`ys>jauU<9=W>>"
    "oY>#AMDiaKXtpzxcu;0^M3l@&ZCWNbVYpx!`AoksNG+7008i@<6U_Hf1Rhm0RR9100000000000000000000000000000000"
    "00000000000000KBJ=A%_3}0D!c=aQ?vg5dZ)H005rF{dxcZ0000001eMO;aw^p002ME7!~7p0R2Az00026%K0<^007`2+_3"
    "}z0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000zh"
    "CvoC~*J)0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "00000000000000000000000000000000000000000000000000W=YM8#RUr"
)


def table() -> bytes | None:
    """Return the committed class table when the running versions match, else ``None``."""
    if (unicodedata.unidata_version, tokenizers.__version__) != _VERSIONS:
        return None
    return zlib.decompress(base64.b85decode(_CLASSES))
