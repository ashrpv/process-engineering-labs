"""Geometry module for applied hydraulics calculations."""

from math import pi


def area(diameter):
    """Circular flow area in m² for a diameter in m."""
    if diameter <= 0:
        raise ValueError("Diameter must be positive")
    return pi * diameter**2 / 4


def bore(outer_mm, wall_mm):
    """Inside diameter in m from a pipe specification OD × wall in mm."""
    if outer_mm <= 2 * wall_mm or wall_mm < 0:
        raise ValueError("Invalid wall thickness or outside diameter")
    return (outer_mm - 2 * wall_mm) / 1000


def hydr_r_ring(r_inner, r_outer):
    """
    Calculate hydraulic radius for ring cross-section.
    
    Args:
        r_inner: Inner radius
        r_outer: Outer radius
        
    Returns:
        Hydraulic radius
    """
    if not 0 <= r_inner < r_outer:
        raise ValueError("The inner radius must be smaller than the outer radius")
    return (r_outer - r_inner) / 2


def hydr_r_square(a):
    """
    Calculate hydraulic radius for square cross-section.
    
    Args:
        a: Side length
        
    Returns:
        Hydraulic radius
    """
    return 0.25 * a


def hydr_r_rectangle(a, b):
    """
    Calculate hydraulic radius for rectangular cross-section.
    
    Args:
        a: Side length 1
        b: Side length 2
        
    Returns:
        Hydraulic radius
    """
    return 0.5 / (1 / a + 1 / b)


def hydr_r_triangle(a):
    """
    Calculate hydraulic radius for equilateral triangle cross-section.
    
    Args:
        a: Side length
        
    Returns:
        Hydraulic radius
    """
    return a / (4 * 3 ** 0.5)
