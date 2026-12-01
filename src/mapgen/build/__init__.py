"""The build service: the BuildMap Temporal workflow, its data types, the VMF builder and checks on built maps.

This package imports nothing, because the Temporal workflow sandbox loads it and must not pull in
the spec, VMF and numpy code. Import `mapgen.build.vmf` for the VMF builder.
"""
