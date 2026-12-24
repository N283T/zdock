# Third-party notices

## RDKit

zchem derives data and algorithms from [RDKit](https://github.com/rdkit/rdkit):

- `src/element_data.zig` is generated from `Code/GraphMol/atomic_data.cpp`.
  Its isotope masses and natural abundances are NIST's "Atomic Weights and
  Isotopic Compositions with Relative Atomic Masses" (J. S. Coursey et al.,
  physics.nist.gov/Comp, a US government work in the public domain), as
  RDKit carries them.
- `src/descriptors3d_data.zig` is generated (`scripts/gen_desc3d_data.py`)
  from `Code/GraphMol/Descriptors/Data3Ddescriptors.cpp` (the relative atomic
  property tables of the Dragon-style descriptors, Guillaume Godin) and
  `DCLV_dots.h` (the 320 standard dots; Copyright (C) 2024 Greg Landrum and
  other RDKit contributors, contributed by NextMove Software). The routines
  of `src/descriptors3d_vectors.zig`, `src/autocorr2d.zig` and `src/dclv.zig`
  follow `AUTOCORR3D.cpp`, `RDF.cpp`, `MORSE.cpp`, `WHIM.cpp`, `GETAWAY.cpp`,
  `AUTOCORR2D.cpp`, `MolData3Ddescriptors.cpp`, `CoulombMat.cpp` and
  `DCLV.cpp` of the same directory (BSD 3-clause licence, below).
  `src/sasa.zig` reimplements the Shrake-Rupley method as the FreeSASA
  library (Mitternacht, F1000Research 2016, 5, 189) applies it for RDKit's
  `rdFreeSASA`; no FreeSASA source is included.
- Valence, aromaticity, kekulization and ring perception follow the behaviour
  of the corresponding RDKit routines and were written with reference to their
  source.
- `src/cip.zig` is a port of `Code/GraphMol/CIPLabeler` (Copyright (C) 2020
  Schrödinger, LLC), which is itself a C++ port of
  [Centres](https://github.com/SiMolecule/centres) by John Mayfield. The
  algorithm is described in Hanson et al., J. Chem. Inf. Model. 2018, 58,
  1755-1765.
- The atom-type table of `src/crippen.zig` is `defaultParamData` of
  `Code/GraphMol/Descriptors/Crippen.cpp`; the patterns of
  `src/fingerprint_pattern.zig` and the key definitions of
  `src/fingerprint_maccs.zig` are those of
  `Code/GraphMol/Fingerprints/PatternFingerprints.cpp` and `MACCS.cpp`. The
  fingerprint algorithms, including that of `src/fingerprint_rdkit.zig`,
  reproduce RDKit's.
- `src/fingerprint_layered.zig`, `src/fingerprint_erg.zig`,
  `src/fingerprint_pharm2d.zig` and `src/fingerprint_mhfp.zig` reproduce
  RDKit's `LayeredFingerprintMol` (`Fingerprints.cpp`), `ReducedGraphs.cpp`
  (Copyright (C) 2013 Greg Landrum; the ErG atom-type SMARTS are RDKit's,
  after Gobbi and Poppinger, Biotech. Bioeng. 61, 47-54, 1998; the method
  is Stiefl et al., J. Chem. Inf. Model. 46, 208-220, 2006),
  `rdkit/Chem/Pharm2D` (`SigFactory.py`, `Generate.py`, `Utils.py`; Copyright
  (C) 2003-2008 Greg Landrum and Rational Discovery LLC; the feature
  definitions of `Gobbi_Pharm2D.py` are copied) and `MHFP.cpp` (MHFP and
  SECFP of Probst and Reymond, J. Cheminform. 10, 66, 2018).
  `src/fingerprint_mhfp_smiles.zig` is a port of parts of
  `Code/GraphMol/new_canon.h`, `new_canon.cpp` (Copyright (C) 2014 Greg
  Landrum, after pseudo-code by Roger Sayle), `Canon.cpp`,
  `Code/RDGeneral/hanoiSort.h` and `SmilesParse/SmilesWrite.cpp`.
- `src/features_data/BaseFeatures.fdef` is `Data/BaseFeatures.fdef` of RDKit
  Release_2026_09_2 (Greg Landrum), unchanged, under RDKit's BSD 3-clause
  licence below; `src/features.zig` follows `MolChemicalFeatures`
  (`FeatureParser.cpp`, `MolChemicalFeatureFactory.cpp`,
  `MolChemicalFeature.cpp`).
- `src/pharm3d.zig` follows `rdkit/Chem/Pharm3D/Pharmacophore.py` and the
  matching functions of `EmbedLib.py` (Copyright (C) 2004-2008 Rational
  Discovery LLC and Greg Landrum); `src/featmap.zig` follows
  `rdkit/Chem/FeatMaps` (`FeatMaps.py`, `FeatMapPoint.py`,
  `FeatMapParser.py`, `FeatMapUtils.py`; Copyright (C) 2006-2013 Greg
  Landrum and Rational Discovery LLC), both under RDKit's BSD 3-clause
  licence below.
- `src/fragments_data/FragmentDescriptors.csv` is `Data/FragmentDescriptors.csv`
  of RDKit Release_2026_09_2, unchanged, under RDKit's BSD 3-clause licence
  below; `src/fragments.zig` follows `Chem/Fragments.py`. `src/estate.zig`
  (`Chem/EState/EState.py`, `EState_VSA.py`), `src/bcut.zig`
  (`Code/GraphMol/Descriptors/BCUT.cpp`, Copyright (C) 2020 Brian P. Kelley),
  the Ipc and Phi functions of `src/topological.zig`
  (`Chem/GraphDescriptors.py`, `Graphs.py`, `ConnectivityDescriptors.cpp`) and
  `src/spacial_score.zig` (`Chem/SpacialScore.py`, RDKit Hackathon 2023;
  Krzyzanowski, Pahl, Grigalunas and Waldmann, J. Med. Chem. 2023) are ports
  of those sources; `src/descriptor_list.zig` lists the names of
  `Descriptors._descList`.
- `src/sa_scores.bin` is the fragment-score table `fpscores.pkl.gz` of
  RDKit's `Contrib/SA_Score` (Release_2026_09_2), converted by
  `scripts/gen_sa_scores.py`; `src/sascore.zig` is a port of its
  `sascorer.py` (Peter Ertl and Greg Landrum; Copyright (c) 2013, Novartis
  Institutes for BioMedical Research Inc., BSD 3-clause licence as stated in
  that file; the data file carries no notice of its own). The method is
  Ertl and Schuffenhauer, J. Cheminformatics 1:8 (2009).
- `src/np_scores.bin` is the model `publicnp.model.gz` of RDKit's
  `Contrib/NP_Score`, converted by `scripts/gen_np_scores.py`;
  `src/npscore.zig` is a port of its `npscorer.py` (Peter Ertl, Novartis
  Institutes for BioMedical Research Inc., BSD 3-clause licence as stated in
  that file; the data file carries no notice of its own). The method is
  Ertl, Roggo and Schuffenhauer, J. Chem. Inf. Model. 48:68 (2008).
- `src/forcefield/uff_params.zig` is generated from `defaultParamData` of
  `Code/ForceField/UFF/Params.cpp`: the parameters of the Universal Force
  Field as published by Rappé, Casewit, Colwell, Goddard and Skiff (J. Am.
  Chem. Soc. 1992, 114, 10024-10035), with the GMP electronegativities RDKit
  adds. `src/forcefield/uff.zig` is a port of RDKit's UFF: the atom typing of
  `Code/GraphMol/ForceFieldHelpers/UFF/AtomTyper.cpp`, the set-up of the
  terms in `Builder.cpp`, and the energy expressions and gradients of
  `Code/ForceField/UFF` (bond stretch, angle bend, torsion, inversion, van
  der Waals), including RDKit's own additions to the published field (the
  angle terms of sp2 atoms in three- and four-membered rings, the correction
  that keeps periodic angle terms from closing).
- `src/forcefield/mmff.zig` is a port of RDKit's MMFF94 and MMFF94s
  implementation by Paolo Tosco (Copyright (C) 2013-2021 Paolo Tosco and
  other RDKit contributors): the atom typing and charges of
  `Code/GraphMol/ForceFieldHelpers/MMFF/AtomTyper.cpp`, MMFF's aromaticity
  model (`setMMFFAromaticity` in `Code/GraphMol/Aromaticity.cpp`), the set-up
  of the terms in `Builder.cpp`, and the energy expressions and gradients of
  `Code/ForceField/MMFF`. The force field is Halgren's (J. Comput. Chem.
  1996, 17, 490-641; MMFF94s: J. Comput. Chem. 1999, 20, 720-729).
  `src/forcefield/mmff_params.zig` is generated from
  `Code/ForceField/MMFF/Params.cpp`, whose MMFF94 and MMFF94s parameter
  tables carry the notice "Copyright (c) Merck and Co., Inc., 1994, 1995,
  1996" (1994-1999 for the MMFF94s tables), "All Rights Reserved", as RDKit
  distributes them; the empirical-rule tables (Herschbach-Laurie
  parameters, covalent radii and Pauling electronegativities) are RDKit's.
  `src/testdata/mmff_reference.sdf` holds conformers and energies computed
  with RDKit.
- `src/forcefield/bfgs.zig` is a port of `Code/Numerics/Optimizer/BFGSOpt.h`,
  RDKit's implementation of the BFGS method and line search described in
  Press et al., Numerical Recipes, sections 9.7 and 10.7.
- `src/embed.zig` follows RDKit's distance geometry embedder
  (`Code/DistGeom`, `Code/GraphMol/DistGeomHelpers`): the rules and constants
  of the bounds matrix, triangle smoothing, the error function and the checks
  on tetrahedral and chiral centres. It is written to that recipe, not
  translated; the differences are listed in `docs/rdkit-differences.md`.
- `src/embed_torsions.zig` is a port of
  `Code/GraphMol/ForceFieldHelpers/CrystalFF/TorsionPreferences.cpp`
  (Copyright (C) 2017-2026 Sereina Riniker and other RDKit contributors),
  and the ETKDG field of `src/embed.zig` follows `construct3DForceField` in
  `Code/DistGeom/DistGeomUtils.cpp` and `minimizeWithExpTorsions` in
  `Code/GraphMol/DistGeomHelpers/Embedder.cpp`. `src/embed_torsions_data.zig`
  is generated from RDKit's `torsionPreferences_v2.in`,
  `torsionPreferences_smallrings.in` and `torsionPreferences_macrocycles.in`:
  the experimental torsion preferences of Riniker and Landrum (J. Chem. Inf.
  Model. 2015, 55, 2562) with the SMARTS patterns of Guba, Meyder, Rarey and
  Hert (J. Chem. Inf. Model. 2016, 56, 1), and the small-ring and macrocycle
  patterns of Wang, Witek, Landrum and Riniker (J. Chem. Inf. Model. 2020,
  60, 2044).
- `src/reaction.zig` is a port of the reaction SMARTS parser and the
  reaction runner in `Code/GraphMol/ChemReactions` (`DaylightParser.cpp`,
  `Reaction.cpp`, `ReactionUtils.cpp`, `ReactionRunner.cpp`; Copyright (c)
  2007-2023, Novartis Institutes for BioMedical Research Inc. and other
  RDKit contributors, distributed under the same three-clause BSD terms).
- `src/molfile_query.zig` builds query molecules from Mol blocks as
  `MolFileParser.cpp`, `MolSGroupParsing.cpp` and `QueryOps.cpp` of
  `Code/GraphMol` do (generic atom definitions, ring bond, substitution,
  unsaturation and hydrogen-count queries); `src/generic_groups.zig` is a
  port of `Code/GraphMol/GenericGroups/GenericGroups.cpp` and `.h` (the
  labels, the group matchers and `genericAtomMatcher`; Copyright (C) 2021
  Greg Landrum, same three-clause BSD terms), its tests taken from
  `generic_tests.cpp`.
- `src/reaction_mdl.zig`, `src/reaction_utils.zig`,
  `src/reaction_fingerprint.zig` and `src/reaction_enumerate.zig` port
  RDKit's `MDLParser.cpp`, `ReactionWriter.cpp`, `ReactionUtils.cpp`,
  `Reaction.cpp`, `SanitizeRxn.cpp`, `ReactionFingerprints.cpp` and
  `Enumerate/` (`CartesianProduct.h`, `RandomSample.h`,
  `RandomSampleAllBBs.h`) in `Code/GraphMol/ChemReactions` (Copyright (c)
  2007-2024, Novartis Institutes for BioMedical Research Inc. and other
  RDKit contributors, same three-clause BSD terms). The random strategies
  reproduce boost's `minstd_rand` and `uniform_int_distribution`
  (Boost Software License 1.0).
- The normalization transforms of `src/standardize.zig` are those of
  `Code/GraphMol/MolStandardize/TransformCatalog/normalizations.in`, and its
  `Normalizer` follows `Code/GraphMol/MolStandardize/Normalize.cpp`
  (Copyright (C) 2018-2021 Susan H. Leung and other RDKit contributors).
  Likewise the acid-base pairs and charge corrections of its `Reionizer`
  (`AcidBaseCatalog/acid_base_pairs.in`, `Charge.cpp`), the salt and solvent
  patterns of its `FragmentRemover` (`FragmentCatalog/fragmentPatterns.in`,
  `Fragment.cpp`) and the patterns of its `MetalDisconnector` (`Metal.cpp`),
  whose procedures it follows, as well as the clean-up and parent functions
  of `MolStandardize.cpp`.
- The tables in `src/filter_data/` are the built-in filter sets of
  `Code/GraphMol/FilterCatalog` (`pains_a.in`, `pains_b.in`, `pains_c.in`,
  `nih.in`, `chembl_*.in` and the BRENK and ZINC tables of `Filters.cpp`;
  Copyright (c) 2015, Novartis Institutes for BioMedical Research Inc.,
  distributed under RDKit's BSD terms), converted by
  `scripts/gen_filter_data.py`. Their origins, as RDKit records them:
  PAINS A, B and C are the patterns of Baell and Holloway, J. Med. Chem.
  2010, 53, 2719-2740; BRENK is Brenk et al., ChemMedChem 2008, 3, 435-444;
  NIH is Doveston et al., Org. Biomol. Chem. 2014, 13, 859-865 and Jadhav
  et al., J. Med. Chem. 2010, 53, 37-51; ZINC is the filter set of
  http://blaster.docking.org/filtering/; the seven ChEMBL sets (Glaxo,
  Dundee, BMS, SureChEMBL, MLSMR, Inpharmatica, LINT) are the ChEMBL 23
  structural alert rule sets as collected in
  https://github.com/PatWalters/rd_filters. RDKit's files state no further
  licence for the individual tables. `src/filter_catalog.zig` follows
  `FilterCatalog.cpp`, `FilterCatalogEntry.cpp` and `FilterMatchers.cpp`.
- `src/rgroup.zig` follows `ReplaceCore`, `ReplaceSidechains`,
  `DeleteSubstructs` and `ReplaceSubstructs` of
  `Code/GraphMol/ChemTransforms/ChemTransforms.cpp`; `src/rgroup_decomp.zig`
  ports the matching, scoring (`RGroupScore.cpp`) and chunked processing
  (`RGroupDecomp.cpp`, `RGroupDecompData.cpp`, `RGroupCore.cpp`) of
  `Code/GraphMol/RGroupDecomposition` (Copyright (C) 2017 Novartis
  Institutes for BioMedical Research); `src/mmpa.zig` is a port of
  `Code/GraphMol/MMPA/MMPA.cpp` (Copyright (C) 2015 Novartis Institutes for
  BioMedical Research); `src/resonance.zig` is a port of
  `Code/GraphMol/Resonance.cpp` (Copyright (C) 2015 Paolo Tosco), including
  its table of Allen electronegativities (Allen, J. Am. Chem. Soc. 1989,
  111, 9003-9014). All are distributed under RDKit's BSD terms.
- `src/diversity.zig` is a port of `Code/SimDivPickers/MaxMinPicker.h`
  (the lazy MaxMin picker of Ashton et al., Quant. Struct.-Act. Relat. 2002,
  21, 598-604) and of `rdkit/ML/Cluster/Butina.py` (Butina, J. Chem. Inf.
  Comput. Sci. 1999, 39, 747-750).
- `src/tautomer.zig` is a port of `Code/GraphMol/MolStandardize/Tautomer.cpp`
  with its transform list (`TautomerCatalog/tautomerTransforms.in`, derived
  from Sitzmann et al., J. Comput. Aided Mol. Des. 2010, 24, 521-551) and
  its scoring terms (Copyright (C) 2018-2021 Susan H. Leung, Greg Landrum
  and other RDKit contributors).
- The E-state atom types and indices of `src/mordred/estate.zig` and
  `src/mordred/moe.zig` are those of `rdkit/Chem/EState` (`AtomTypes.py`,
  `EState.py`, `EState_VSA.py`).
- `src/align.zig` follows `Code/Numerics/Alignment/AlignPoints.cpp` (the
  quaternion superposition and its residual) and
  `Code/GraphMol/MolAlign/AlignMolecules.cpp` (`AlignMol`, `GetBestRMS`,
  `CalcRMS`, the symmetrization of conjugated terminal groups); the
  RMSD pruning of `embed.embedMultiple` follows `_isConfFarFromRest` and
  `getMolSelfMatches` in `Code/GraphMol/DistGeomHelpers/Embedder.cpp`.
- `src/o3a.zig` is a port of `Code/GraphMol/MolAlign/O3AAlignMolecules.cpp`
  (Copyright (C) 2013-2018 Paolo Tosco, Greg Landrum), the Open3DAlign
  algorithm of Tosco, Balle and Shiri (J. Comput.-Aided Mol. Des. 2011, 25,
  777), including its transcription of the linear assignment solver of
  Jonker and Volgenant (Computing 1987, 38, 325); `src/o3a_data.zig` is its
  MMFF atom-type similarity matrix (`mmffSimMatrix`).
- `src/tfd.zig` is a port of `rdkit/Chem/TorsionFingerprints.py`
  (Copyright (C) 2014-2024 Sereina Riniker and other RDKit contributors),
  after Schulz-Gasch, Schaerfe, Guba and Rarey, J. Chem. Inf. Model. 2012,
  52, 1499.
- `src/descriptors3d.zig` follows `Code/GraphMol/Descriptors/PMI.cpp` and
  the inertia and gyration tensors of
  `Code/GraphMol/MolTransforms/MolTransforms.cpp`; its PBF follows
  `Code/GraphMol/Descriptors/PBF.cpp` (see the notice of the Institute of
  Cancer Research below).
- `src/usr.zig` is a port of `Code/GraphMol/Descriptors/USRDescriptor.cpp`
  (Copyright (c) 2013, Novartis Institutes for BioMedical Research Inc.,
  BSD three-clause terms as in that file), with its default feature SMARTS
  (after Schreyer and Blundell, J. Cheminformatics 2012, 4, 27); the method
  is Ballester and Richards, Proc. R. Soc. A 2007, 463, 1307.
  `src/shape.zig` follows `Code/GraphMol/ShapeHelpers` (`ShapeEncoder.cpp`,
  `ShapeUtils.cpp`) and the grid code of `Code/Geometry/UniformGrid3D.cpp`
  and `GridUtils.cpp`; `src/mol_transforms.zig` follows
  `Code/GraphMol/MolTransforms/MolTransforms.cpp` and, for the sign of the
  principal axes, repeats the 3 x 3 self-adjoint eigenvalue algorithm of
  Eigen (`SelfAdjointEigenSolver`, Tridiagonalization and QR steps; Eigen is
  licensed under the Mozilla Public License 2.0).
- `src/scaffold_network.zig` is a port of
  `Code/GraphMol/ScaffoldNetwork/ScaffoldNetwork.cpp` (Copyright (C)
  2019 Greg Landrum and other RDKit contributors), including its list of
  BRICS bond-breaking reactions; the method is Varin et al., J. Chem. Inf.
  Model. 2011, 51, 1528-1541.
- `hydrogens.addHsWithCoords` is a port of `setTerminalAtomCoords` in
  `Code/GraphMol/AddHs.cpp`.
- The distance rule of `src/determine_bonds.zig` (`connect`) is that of
  `ConnectTheDots` in `Code/GraphMol/FileParsers/ProximityBonds.cpp` and of
  `connectivityVdW` in `Code/GraphMol/DetermineBonds/DetermineBonds.cpp`
  (Copyright (C) 2022 Sreya Gogineni and other RDKit contributors). The
  readers in `src/xyz.zig`, `src/mol2.zig` and `src/pdb.zig` follow the
  record layouts and conventions of `XYZFileParser.cpp`,
  `Mol2FileParser.cpp` (Copyright (c) 2008-2023, Novartis Institutes for
  BioMedical Research Inc. and other RDKit contributors) and `PDBParser.cpp`
  (element and charge columns, alternate locations, bond orders from
  repeated `CONECT` entries).
- `src/sequence.zig` follows `Code/GraphMol/FileParsers/SequenceParsers.cpp`
  and `SequenceWriters.cpp` (Copyright (C) 2015, 2016 Greg Landrum and
  NextMove Software): the residue templates (atoms, bonds, tetrahedral
  marks), the HELM grammar and the writers. `src/mrv.zig` follows
  `Code/GraphMol/MarvinParse/MarvinParser.cpp`, `MarvinDefs.cpp` and
  `MarvinWriter.cpp` (Copyright (C) 2022-2023 Tad Hurst, Greg Landrum and
  other RDKit contributors). `src/cdxml.zig` follows
  `Code/GraphMol/FileParsers/CDXMLParser.cpp` (Copyright (c) 2022 Brian P
  Kelley) and the fragment joining of
  `Code/GraphMol/ChemTransforms/MolZip.cpp`. All are under the RDKit BSD
  license.
- The BRICS environments and bond types of `src/brics.zig` are those of
  `rdkit/Chem/BRICS.py` (Copyright (c) 2009, Novartis Institutes for
  BioMedical Research Inc.; after Degen et al., ChemMedChem 2008, 3,
  1503-1507) and of `Code/GraphMol/ChemTransforms/MolFragmenter.cpp`
  (Copyright (C) 2013-2025 Greg Landrum and other RDKit contributors), and
  its procedures follow those files; `src/fragment.zig` follows
  `fragmentOnBonds` of the latter. The RECAP reactions of `src/recap.zig`
  are those of `rdkit/Chem/Recap.py` (Copyright (c) 2007, Novartis
  Institutes for BioMedical Research Inc.; after Lewell et al., J. Chem.
  Inf. Comput. Sci. 1998, 38, 511-522), whose decomposition it follows. The
  Novartis files are distributed under the same three-clause BSD terms.
  `src/stereoisomers.zig` follows the options and procedure of
  `rdkit/Chem/EnumerateStereoisomers.py`.
- The abbreviation and linker definitions of `src/abbreviations.zig` are
  `defaultAbbreviations` and `defaultLinkers` of
  `Code/GraphMol/Abbreviations/AbbreviationsUtils.cpp` (Copyright (C) 2020
  Greg Landrum and T5 Informatics GmbH; RDKit adapted them from the Open
  Babel superatom list, originally from OSRA,
  http://cactus.nci.nih.gov/osra/), copied unchanged; the module follows
  that file and `Abbreviations.cpp`. `src/query_adjust.zig` follows
  `Code/GraphMol/AdjustQuery.cpp` (Copyright (c) 2015-2020 Greg Landrum),
  and `src/tautomer_query.zig` follows
  `Code/GraphMol/TautomerQuery/TautomerQuery.cpp` (Copyright 2020
  Schrodinger, Inc; Gareth Jones).

RDKit is distributed under the BSD 3-Clause License:

```
BSD 3-Clause License

Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti and others
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## mordred

`src/mordred.zig` and `src/mordred/` port the 2D descriptors of
[mordred](https://github.com/mordred-descriptor/mordred) (Moriwaki et al.,
J. Cheminform. 2018, 10, 4) and of its maintained fork
[mordredcommunity](https://github.com/JacksonBurns/mordred-community): the
descriptor definitions, their names and order, and which values are missing
follow mordred's source, as do the 3D descriptors and the solvent
accessible surface area of `src/mordred/surface_area.zig` (a port of
mordred's `surface_area` subpackage). The atomic property tables under
`src/mordred/data/` are mordred's `mordred/data` files, unchanged. Each
names its source in its first lines; `pauling_electron_negativity.txt` holds
the values of `electroneg-pauling.txt` in the Chemistry Development Kit
(https://github.com/cdk/cdk), a table of the Blue Obelisk Data Repository
that its own header places under the MIT License, apart from the LGPL of
the CDK's code (notice below).

mordred and mordredcommunity are distributed under the BSD 3-Clause License:

```
Copyright (c) 2015-2017, Hirotomo Moriwaki
Copyright (c) 2023, Jackson Burns and the mordredcommunity Team
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
may be used to endorse or promote products derived from this software without
specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Pauling electronegativities (Blue Obelisk Data Repository)

`src/mordred/data/pauling_electron_negativity.txt`, as distributed by
mordred, carries the 94 values of the CDK's `electroneg-pauling.txt`
("License: The MIT License"):

```
Copyright: Blue Obelisk Data Repository

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included
in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
IN THE SOFTWARE.
```

## Molecular hashes, registration hash and JSON interchange (RDKit)

Under the BSD 3-Clause License of RDKit above:

- `src/molhash.zig` is a port of `Code/GraphMol/MolHash/hashfunctions.cpp`
  (header: "Copyright (C) 2011-2024 NextMove Software and other RDKit
  contributors", the MolHash code NextMove Software contributed to RDKit),
  with the bond-flag SMARTS of its `getBondFlags` and the element order of
  `mf.h` ("Copyright (C) 2016-2022 NextMove Software and other RDKit
  contributors"). Where zchem's result deliberately differs, see
  `docs/rdkit-differences.md`, "Molecular hashes".
- `src/reghash.zig` follows `rdkit/Chem/RegistrationHash.py` (Copyright (C)
  2022 Schrodinger, LLC).
- `src/json.zig` reads and writes the format of
  `Code/GraphMol/MolInterchange` (Copyright (C) 2018-2022 Greg Landrum), which
  is based on the commonchem molecule format.

## Plane of best fit (RDKit `PBF.cpp`)

The PBF descriptor of `src/descriptors3d.zig` follows the RDKit file
`Code/GraphMol/Descriptors/PBF.cpp`, written by Nicholas Firth (Firth,
Brown and Blagg, J. Chem. Inf. Model. 2012, 52, 2516-2525), which carries
this notice:

```
Copyright (c) 2012, Institue of Cancer Research.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above
      copyright notice, this list of conditions and the following
      disclaimer in the documentation and/or other materials provided
      with the distribution.
    * Neither the name of Institue of Cancer Research.
      nor the names of its contributors may be used to endorse or promote
      products derived from this software without specific prior written
      permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## xyz2mol

The bond-order problem solved in `src/determine_bonds.zig` and the valence
and charge rules it starts from are those of xyz2mol by Jan H. Jensen's
group (<https://github.com/jensengroup/xyz2mol>; Kim and Kim, Bull. Korean
Chem. Soc. 2015, 36, 1769-1777), which RDKit's `DetermineBondOrders` ports.
The search in zchem is written anew (states with costs, iterative
deepening in canonical atom order, a b-matching per conjugated system), but
the problem statement and its valence tables come from there. xyz2mol is
distributed under the MIT License:

```
MIT License

Copyright (c) 2018 Jensen Group

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Dimorphite-DL

`src/protonation_data/site_substructures.smarts` is
`dimorphite_dl/smarts/site_substructures.smarts` of
[Dimorphite-DL](https://github.com/durrantlab/dimorphite_dl) 2.1.0
(Ropp et al., J. Cheminform. 2019, 11, 14), unchanged. `src/protonation.zig`
ports its algorithm: the neutralization reactions of `neutralize.py`, the
site detection of `protonate/detect.py`, and the charge assignment and
variant enumeration of `protonate/change.py` and `protonate/run.py`.
Dimorphite-DL is distributed under the Apache License, Version 2.0:

```
Copyright 2025 durrantlab

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## selfies

`src/selfies.zig` is a port of the
[selfies](https://github.com/aspuru-guzik-group/selfies) package 2.2.0
(Krenn et al., Mach. Learn.: Sci. Technol. 2020, 1, 045024; Lo et al.,
Digital Discovery 2023): its grammar (`grammar_rules.py`, `decoder.py`,
`encoder.py`), its SMILES reading and writing (`utils/smiles_utils.py`,
`mol_graph.py`), the default semantic constraints (`bond_constraints.py`)
and the index alphabet and element list (`constants.py`). The selfies
package is distributed under the Apache License, Version 2.0:

```
Copyright 2019 Mario Krenn

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## rdchiral

`src/reaction_template.zig` (template extraction) and
`src/reaction_retro.zig` (template application) are ports of
[rdchiral](https://github.com/connorcoley/rdchiral) (Coley, Green and
Jensen, J. Chem. Inf. Model. 2019, 59, 2529): `template_extractor.py`,
`main.py`, `chiral.py`, `bonds.py`, `clean.py` and `initialization.py`,
function by function. rdchiral is distributed under the MIT License:

```
MIT License

Copyright (c) 2017 Connor Coley

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## DeepSMILES

`src/deepsmiles.zig` is a port of the
[deepsmiles](https://github.com/baoilleach/deepsmiles) package 1.0
(O'Boyle and Dalke, ChemRxiv 2018; `encode.py`, `decode.py`), distributed
under the MIT License:

```
Copyright 2018 NextMove Software

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## IUPAC InChI

With `zig build -Dinchi=PATH`, zchem compiles the IUPAC InChI library
(<https://github.com/IUPAC-InChI/InChI>, release 1.07.5: the C sources of
`INCHI-1-SRC/INCHI_BASE/src` and `INCHI-1-SRC/INCHI_API/libinchi/src`) and
links it statically into its binaries; `src/inchi.zig` calls it. No InChI
source is part of this repository, but a binary built with the option
contains the library, which is distributed under the MIT License (the
`LICENSE` file of release 1.07.5, unchanged):

```
MIT License

Copyright (c) 2024 InChI Project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The clean-up of reconstructed structures in `src/inchi_cleanup.zig` is a
port of the `cleanUp` functions of RDKit's `External/INCHI-API/inchi.cpp`
(BSD 3-clause licence, above), and `src/inchi.zig` follows the same file's
`MolToInchi` and `InchiToMol`.

## Property models

- `src/bottcher.zig` implements Boettcher's complexity (J. Chem. Inf. Model.
  56:462 (2016)) following the definitions of
  https://github.com/boskovicgroup/bottchercomplexity (BSD 3-clause licence,
  Copyright (c) 2020, Boskovic Research Group); no code was copied, the test
  values are those of the paper's tables as listed in that repository.
- The BBB score in `src/property_models.zig` is the model of Gupta et al., J.
  Med. Chem. 62:9824 (2019): its functions, coefficients, ranges and weights
  are Table 1 (equations 1 and 2) of the paper, and the tests use the
  paper's Table 3 and the calculator in its Supporting Information. The
  implementation at https://github.com/gkxiao/BBB-score (no licence stated)
  was only consulted as a cross-check; the code is written anew. The CNS MPO limits are Table 1 of Wager
  et al., ACS Chem. Neurosci. 1:435 (2010); the ESOL coefficients are those of
  Delaney, J. Chem. Inf. Comput. Sci. 44:1000 (2004).
- The NP-likeness model data is described under RDKit above.

## Jazzy and kallisto

`src/jazzy.zig` is a port of [Jazzy](https://github.com/AstraZeneca/jazzy)
0.1.3 (G. M. Ghiandoni and E. Caldeweyher, Sci. Rep. 2023, 13, 4143):
`jazzy/core.py` and the routes of `jazzy/api.py`, with the parameters of
`jazzy/config.py`. `src/kallisto.zig` is a port of the functions of
[kallisto](https://github.com/AstraZeneca/kallisto) 1.0.10 (E. Caldeweyher,
J. Open Source Softw. 2021, 6, 3050) that Jazzy calls
(`getCoordinationNumbers`, `getAtomicPartialCharges`, `getPolarizabilities`,
`getVanDerWaalsRadii` of `kallisto/methods.py`), and `src/kallisto_data.zig`
is generated from kallisto's tables (`kallisto/data`) by
`scripts/gen_kallisto_data.py`, the reference polarizabilities reduced to
what the static polarizability needs. Both are translations into Zig with
the changes listed in `docs/other-tools-differences.md`.
`src/testdata/jazzy_reference.sdf` holds conformers made by RDKit with the
values Jazzy computes on them. Both packages are distributed under the
Apache License, Version 2.0:

```
Copyright 2021 Eike Caldeweyher and Gian Marco Ghiandoni (Jazzy)
Copyright 2021 Eike Caldeweyher (kallisto)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## Kind and Fiehn

The element ratio limits and multiple element count restrictions of
`src/formula_search.zig` are those of Tables 2 and 3 of T. Kind and O. Fiehn,
"Seven Golden Rules for heuristic filtering of molecular formulas obtained by
accurate mass spectrometry", BMC Bioinformatics 8, 105 (2007), an open access
article (CC BY 2.0); the code is written from the paper's description.

## ScaffoldGraph, scaffold trees

`src/scaffold_tree.zig` follows
[ScaffoldGraph](https://github.com/UCLCheminformatics/ScaffoldGraph) 1.1
(`scaffoldgraph/tree.py`, `core/fragment.py`, `prioritization/original_rules.py`)
step by step, which implements Schuffenhauer et al., J. Chem. Inf. Model.
2007, 47, 47-58. ScaffoldGraph is distributed under the MIT License:

```
MIT License

Copyright (c) 2019 OliverBScott

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Functional groups (RDKit `Contrib/IFG`) and ring puckering

`src/functional_groups.zig` is a port of `Contrib/IFG/ifg.py` of RDKit
(Richard Hall and Guillaume Godin, 2017; BSD 3-clause licence, above), which
implements Ertl, J. Cheminform. 2017, 9:36. `src/ring_analysis.zig`
implements the puckering coordinates of Cremer and Pople, J. Am. Chem. Soc.
1975, 97, 1354 from the paper's formulas.

## MAP4 (reymond-group/map4)

`src/fingerprint_map4.zig` follows the shingling of `map4/map4.py` of
[reymond-group/map4](https://github.com/reymond-group/map4) (Capecchi,
Probst and Reymond, J. Cheminform. 12, 43, 2020), which is distributed
under the MIT licence:

```
MIT License

Copyright (c) 2017 GDB / Reymond Research Group

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

`map4.Tmap` (`--minhash tmap`) follows the MinHash of `src/minhash.cc` of
[reymond-group/tmap](https://github.com/reymond-group/tmap) (the
permutations drawn from `std::mt19937`, the redrawn `b`, FNV-1a hashes of
the shingles), distributed under the MIT licence:

```
The MIT License (MIT)

Copyright © 2019 Daniel Probst

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## E3FP, ElectroShape and 3D pharmacophore bits

`src/fingerprint_e3fp.zig` is an independent implementation of E3FP (Axen
et al., J. Med. Chem. 60, 7393, 2017). The reference package,
[keiserlab/e3fp](https://github.com/keiserlab/e3fp), is distributed under
the LGPL-3.0, and none of its code is copied or translated into this
project: the module was written from the paper's description of the method
and from the package's observable behaviour. The package was read only to
fix what a description cannot give: the default parameters (level 5, shell
radius multiplier 1.718, stereo indicators on, duplicate substructures
removed, atoms without bonds left out), the atom invariants of the first
identifiers, the codes of the unit-sphere positions of the neighbours, the
order of the numbers hashed and the hash itself (MurmurHash3, 32 bit,
seed 0, of the numbers as 64-bit integers). Data formats, constants and
numbers of that kind are not copyrightable. The module has its own
structure (flat arrays of identifiers and atom bit sets per level, not the
package's shell and substructure objects). Its output is compatible with
the package's: `scripts/compare_fingerprints_3d.py` compares the bit
indices of both.

`src/fingerprint_electroshape.zig` follows the descriptor of Armstrong et
al., J. Comput. Aided Mol. Des. 24, 789, 2010, as implemented by
`oddt.shape.electroshape` of [ODDT](https://github.com/oddt/oddt)
(BSD-3-Clause, Copyright (c) 2014, Maciej Wojcikowski), whose results it
reproduces. The licence text of ODDT is the standard three-clause BSD
licence: redistributions of source must retain the copyright notice, this
list of conditions and the disclaimer; neither the name of the copyright
holder nor of the contributors may be used to endorse derived products.

The 3D mode of `src/fingerprint_pharm2d.zig` follows RDKit's
`Pharm2D/Generate.py` called with a 3D distance matrix (RDKit, BSD
3-clause licence, above).

`src/forcefield/constraints.zig` is a port of RDKit's `Code/ForceField`
`DistanceConstraint.cpp`, `AngleConstraint.cpp`, `TorsionConstraint.cpp` and
`PositionConstraint.cpp` and of the fixed points of `ForceField.cpp` (BSD
3-clause licence, above). `src/forcefield/lbfgs.zig` follows Nocedal and
Wright, "Numerical Optimization" (2nd ed.), algorithms 7.4, 3.5 and 3.6.

## BRICSBuild, molzip and MolEnumerator (RDKit)

Under the BSD 3-Clause License of RDKit above:

- `src/brics_build.zig` follows `BRICSBuild` of `rdkit/Chem/BRICS.py`
  (Copyright (c) 2009, Novartis Institutes for BioMedical Research Inc.; the
  environments and bond types are those ported in `src/brics.zig`).
- `src/molzip.zig` is a port of `Code/GraphMol/ChemTransforms/MolZip.cpp`
  (Copyright (C) 2020-2025 Brian Kelley and other RDKit contributors).
- `src/mol_enumerator.zig` follows `Code/GraphMol/MolEnumerator`
  (`MolEnumerator.cpp`, `PositionVariation.cpp`, `LinkNode.cpp` and
  `RepeatUnit.cpp`; Copyright (C) 2020-2021 Greg Landrum and T5
  Informatics GmbH). Where zchem deliberately differs, see
  `docs/rdkit-differences.md`, "Building, joining and enumerating". Its
  reading of CXSMILES `LN:`, `m:` and `Sg:` fields follows
  `Code/GraphMol/SmilesParse/CXSmilesOps.cpp` (`parse_linknodes`,
  `parse_variable_attachments`, `parse_polymer_sgroup`,
  `finalizePolymerSGroup`; same three-clause BSD terms).

## RASCAL and Fraggle

`src/rascal.zig` is a port of RDKit's `Code/GraphMol/RascalMCES`
(`RascalMCES.cpp`, `PartitionSet.cpp`, `RascalResult.cpp`; Copyright (C)
David Cosgrove 2023, under RDKit's BSD 3-clause licence, above), after J. W.
Raymond, E. J. Gardiner and P. Willett, "RASCAL: Calculation of Graph
Similarity using Maximum Common Edge Subgraphs", The Computer Journal 45,
631-644 (2002). The linear assignment is zchem's own; RDKit's copy of scipy's
solver is not used.

`src/fraggle.zig` is a port of `rdkit/Chem/Fraggle/FraggleSim.py` of RDKit
Release_2026_09_2 (Created by Jameed Hussain, May 2013), which carries its
own licence:

```
Copyright (c) 2013, GlaxoSmithKline Research & Development Ltd.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above
      copyright notice, this list of conditions and the following
      disclaimer in the documentation and/or other materials provided
      with the distribution.
    * Neither the name of GlaxoSmithKline Research & Development Ltd.
      nor the names of its contributors may be used to endorse or promote
      products derived from this software without specific prior written
      permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Zig's compiler_rt and standard library (`src/libm.zig`)

`src/libm.zig` copies the f64 `exp`, `log`, `log2`, `log10`, `sin` and
`cos` of Zig 0.16's `lib/compiler_rt` (with their argument reduction,
`rem_pio2.zig` and `rem_pio2_large.zig`) and `std.math.pow`. Zig is
distributed under the MIT License (Copyright (c) Zig contributors). The
compiler_rt functions are ports of [musl](https://musl.libc.org)'s
(MIT License, Copyright (c) 2005-2020 Rich Felker, et al.), which take the
algorithms of FreeBSD's msun (Copyright (C) 1993 by Sun Microsystems, Inc.
"Developed at SunPro, a Sun Microsystems, Inc. business. Permission to use,
copy, modify, and distribute this software is freely granted, provided that
this notice is preserved.") and of Arm's optimized-routines (`log`; MIT
License, Copyright (c) 2018, Arm Limited). `std.math.pow` is a port of Go's
`math.Pow` (BSD 3-Clause License, Copyright (c) 2009 The Go Authors). `erf`
is a port of musl's `src/math/erf.c` (FreeBSD's `s_erf.c`, under the same
Sun Microsystems notice).

```
The MIT License (Expat)

Copyright (c) Zig contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## wwPDB Chemical Component Dictionary (test data)

`src/testdata/ccd_sample.tsv` (the golden test) holds component ids and the
OpenEye and CACTVS SMILES of a sample of the wwPDB Chemical Component
Dictionary (https://www.wwpdb.org/data/ccd), as `scripts/extract_ccd_smiles.py`
extracts them. The wwPDB makes the data files of the PDB archive, the
dictionary included, available under the CC0 1.0 Universal public domain
dedication; no notice is required, and this one records the source.
